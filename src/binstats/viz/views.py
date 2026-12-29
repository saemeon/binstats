"""The views: each a function from a page's state (``ViewState``) to a figure, registered per slot.

A view selects (``ViewState.selection``), computes (``compute``) and draws
(``figures``); no Dash. The slots (``SLOTS``): the map, the main chart, the
distribution in a period, the flows, the weights and the data. Each ``View`` declares
what a page needs to offer it (``needs``, a subset of ``facts(page, h)``: the page's
description and its histogram's axes and measures); a page offers every view it
supports. Most views show one binstats verb: a statistic over time or by group, a
representation of the distribution, a comparison with the reference period, a
decomposition.

To add a view: write ``draw(state: ViewState) -> go.Figure`` and pass it to
``app.build`` (``views={"chart": {"key": View("Label", frozenset({"distribution"}), draw)}}``);
a new slot key adds a slot.
"""

import dataclasses
import itertools
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast

import plotly.graph_objects as go
import polars as pl

from . import _core as binstats
from . import compute, data, figures
from .spec import (
    Card,
    Control,
    Distribution,
    Measures,
    Page,
    contributions_of,
    distribution_of,
    flows_of,
    map_of,
    stored_edges,
    time_of,
)
from .state import ViewState

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class View:
    """A registered view: its ``label`` in the menu, what a page needs to offer it, ``draw``, its own ``controls``, and its table.

    The view's own controls are shown while it is chosen; ``draw`` reads their values
    with ``state.option(key, default)``. ``export``: the state to ``(kind, table)``, the
    data the view draws, saved as CSV and drawn to a file by the project's renderer of
    that kind (``export.Renderers``); None: the figure's traces (``export.traces_table``).
    """

    label: str
    needs: frozenset[str]
    draw: Callable[[ViewState], go.Figure]
    controls: tuple[Control, ...] = ()
    export: Callable[[ViewState], tuple[str | None, pl.DataFrame]] | None = None


@dataclass(frozen=True)
class Slot:
    """A place on the page for one figure: its ``label`` in the view controls and the figure's ``height``."""

    label: str
    height: str


def facts(page: Page, h: pl.DataFrame | pl.LazyFrame) -> frozenset[str]:
    """Return what a page offers views: from its description and from its histogram.

    The description: its kind, ``time``, ``groups``, ``pooled`` (no axis always
    grouped), ``bands``, ``level``, ``measures``, ``map``, ``flows``, ``map_flows``
    (flows ending on the map's regions), ``interval_facet``. The histogram:
    ``measure:<name>`` for each measure; ``positive`` (the distribution axis has no
    negative values), ``around_zero`` (it has values on both sides of zero); ``variance`` and ``theil`` (the stored sums they need for the
    distribution axis).
    """
    schema = binstats.schema(h)
    found = {page.kind, *(f"measure:{m}" for m in schema.measures)}
    described = {
        "time": page.time is not None,
        "groups": bool(page.groupable),
        "pooled": not page.always_by,
        "map": page.map is not None,
        "flows": page.flows is not None,
        "map_flows": page.map is not None
        and page.flows is not None
        and page.flows.destination == page.map.axis,
        "interval_facet": any(f.is_interval for f in page.facets.values()),
    }
    found |= {name for name, present in described.items() if present}
    content = page.content
    if isinstance(content, Distribution):
        found |= {
            name
            for name, present in (
                ("bands", content.bands),
                ("level", content.level),
                ("shares", content.bands or content.share_edges),
            )
            if present
        }
        axis = content.axis
        if axis in schema.axes:
            stored = stored_edges(h, axis)
            if stored[0] >= 0:
                found.add("positive")
            if stored[0] < 0 < stored[-1]:
                found.add("around_zero")
        if {f"sum_{axis}", f"sum_{axis}_sq"} <= set(schema.measures):
            found.add("variance")
        if {f"sum_{axis}", f"sum_{axis}_log", f"sum_{axis}_xlog"} <= set(
            schema.measures
        ):
            found.add("theil")
    elif content.measures is not None:
        found.add("measures")
    return frozenset(found)


def drawn(view: "View", view_state: ViewState) -> tuple[go.Figure, bool]:
    """Return the view's figure and whether the view failed: then a note with the error (the page keeps working); a note too if the selection leaves nothing to compute on."""
    if view_state.selection.is_empty():
        return figures.message(figures.EMPTY), False
    try:
        return view.draw(view_state), False
    except Exception as error:
        logger.exception("view %r on page %r failed", view.label, view_state.page.name)
        words = f"{view.label}: cannot be drawn for this selection ({type(error).__name__}: {error})"
        return figures.message(words[:300]), True


def offered(registry: Mapping[str, View], have: frozenset[str]) -> dict[str, str]:
    """Return the views of ``registry`` a page with the facts ``have`` offers, by key: their labels."""
    return {key: view.label for key, view in registry.items() if view.needs <= have}


def _note(state: ViewState, label: str) -> go.Figure:
    """Return a note to choose a grouping."""
    hint = "Group by" if state.page.kind == "distribution" else "Split the parts by"
    return figures.message(f"{label}: choose a grouping under '{hint}'.")


def _groups(state: ViewState) -> list[str]:
    """Return the chosen groupings beyond the axes always grouped."""
    return [a for a in state.by if a not in state.page.always_by]


def _time(state: ViewState) -> str:
    """Return the time axis's column."""
    return time_of(state.page).name


def _content(state: ViewState) -> Distribution:
    """Return the page's distribution."""
    return distribution_of(state.page)


def _ref(state: ViewState) -> str:
    """Return the reference period's name in titles."""
    return time_of(state.page).ref_label


# ---------------------------------------------------------------------------
# Chart: a statistic over time and by group (statistics)
# ---------------------------------------------------------------------------


def _cards(
    state: ViewState, cards: tuple[Card, ...], by: Callable[[Card], list[str]]
) -> tuple[Card, ...]:
    """Return the cards with their grouping replaced by ``by(card)`` (their comparison's facet kept)."""
    return tuple(state.as_drawn(card, tuple(by(card))) for card in cards)


def _series(
    state: ViewState, drawn: tuple[Card, ...] | None = None, *, several: bool = True
) -> tuple[pl.DataFrame, pl.DataFrame | None, tuple[Card, ...], int]:
    """Return the cards' statistics over time (every card's, or the first card's first), the reference (or None), the cards as drawn and the series left raw.

    With regions selected on the map, each is its own line (the map's axis added to
    each card's grouping) and the reference is all regions together
    (``compute.compare_regions``).
    """
    page = state.page
    cards = (
        (drawn if drawn is not None else state.cards)
        if several
        else (state.first_only(),)
    )
    restricted = compute.compare_regions(page, [], state.chosen, state.grids)[1]
    cards = _cards(
        state,
        cards,
        lambda card: compute.compare_regions(
            page, compute.grouping_of(card), state.chosen, state.grids
        )[0],
    )
    table, raw = state.series(cards)
    reference = None
    if restricted:
        axis = map_of(page).axis
        others = _cards(
            state,
            cards,
            lambda card: [a for a in compute.grouping_of(card) if a != axis],
        )
        reference, _ = state.series(others, without=(axis,))
    return table, reference, cards, raw


def _lines(state: ViewState, *, panelled: bool) -> go.Figure:
    """Draw the cards' statistics over time, one line per group and statistic, or one chart per group of each card's first grouping.

    Statistics in different units get a chart each (in the units of the axis, or their
    own); one chart per group draws those in the first one's unit.
    """
    drawn = state.cards if not panelled else state.same_unit()
    table, reference, cards, raw = _series(state, drawn)
    if table.is_empty():
        return figures.message(figures.EMPTY)
    units = table["unit"].n_unique() > 1
    if panelled:
        if not all(card.by for card in cards):
            return _note(state, "One chart per group")
        table = pl.concat(
            [
                compute.panels(
                    table.filter(pl.col("card") == i),
                    state.page,
                    compute.grouping_of(card),
                    state.grids,
                )
                for i, card in enumerate(cards)
            ],
            how="diagonal_relaxed",
        )
        reference = (
            None if reference is None else reference.with_columns(panel=pl.lit(""))
        )
    elif units:
        table = table.with_columns(panel=pl.col("unit_label"))
    label = None
    if reference is not None:
        label = map_of(state.page).geography.total
        if units and not panelled:
            reference = reference.with_columns(panel=pl.col("unit_label"))
        table = compute.with_reference(
            table,
            reference.drop("panel", strict=False) if panelled else reference,
            state.page,
            label,
            panelled=panelled or units,
        )
    title = figures.adjusted_title(
        state.statistics_label(drawn) + _left_out(state, drawn), False, raw
    )
    return figures.time_series(
        table, title, time=_time(state), reference=label, fmt=state.fmt
    )


def lines(state: ViewState) -> go.Figure:
    """Draw the cards' statistics over time, one line per group (and selected region), with the reference."""
    return _lines(state, panelled=False)


def panels(state: ViewState) -> go.Figure:
    """Draw the cards' statistics over time, one chart per group of each card's first grouping."""
    return _lines(state, panelled=True)


def time_by_group(state: ViewState) -> go.Figure:
    """Draw the first card's first statistic as colour: one row per group, one column per period."""
    table, _, cards, raw = _series(state, several=False)
    if not cards[0].by:
        return _note(state, "Heatmap of time by group")
    title = figures.adjusted_title(state.statistic_label, False, raw)
    return figures.heatmap(
        table, _time(state), "series", "value", title, z_format=state.fmt
    )


def scatter(state: ViewState) -> go.Figure:
    """Draw each group as a dot: the first card's first statistic in the period against its change since the reference period."""
    table, _, cards, _ = _series(state, several=False)
    if not cards[0].by:
        return _note(state, "Groups: level and change")
    points = compute.level_and_change(table, state.page, state.period)
    label = state.statistic_label
    title = f"{label} by group{state.when}: level and change since {_ref(state)}"
    return figures.scatter(
        points,
        title,
        x_label=label,
        y_label=f"change since {_ref(state)}",
        fmt=state.fmt,
    )


def _left_out(state: ViewState, drawn: tuple[Card, ...]) -> str:
    """Return a note on the statistics chosen but not drawn (in another unit)."""
    kept = set(state.kind_names(drawn)) if drawn else set()
    left = [name for name in state.kind_names() if name not in kept]
    return f" ({'; '.join(left)}: in other units, left out)" if left else ""


def group_bars(state: ViewState) -> go.Figure:
    """Draw the cards' statistics per group in the period as bars, side by side (those in the first one's unit)."""
    cards = state.same_unit()
    if not any(card.by for card in cards):
        return _note(state, "By group")
    table = state.by_group(cards)
    title = (
        f"{state.statistics_label(cards)} by group{state.when}{_left_out(state, cards)}"
    )
    return figures.group_bars(table, title, fmt=state.fmt)


def by_percentile(state: ViewState) -> go.Figure:
    """Draw the statistic by percentile of the level (e.g. the distance), in the period."""
    # the view is offered for a page with a level
    page, level = state.page, cast("str", _content(state).level)
    # the level on its own grid, as stored: no facet on it, its grouping dropped
    h = state.on_grids({a: g for a, g in state.grids.items() if a != level})
    h = data.select(h, page, {a: v for a, v in state.chosen.items() if a != level})
    by = [a for a in state.by if a != level]
    cards = state.same_unit()
    table = state.by_group(cards, by=(level, *by), h=h, source=("level", level))
    # the groups of each series: the grouping, and the facet a group comparison runs along
    by = [
        a
        for a in dict.fromkeys(
            a
            for card in cards
            for a in compute.grouping_of(state.as_drawn(card, (level, *by)))
        )
        if a != level
    ]
    table = table.sort(
        "statistic", *compute.key_columns(table, by), f"{level}_lo", maintain_order=True
    )
    group = ["statistic", *compute.key_columns(table, by)]
    total = pl.col("count").sum().over(group)
    cumulative = pl.col("count").cum_sum().over(group)
    # each bin of the level at the middle of its share of the weight: its percentile
    table = table.with_columns(
        percentile=(cumulative - pl.col("count") / 2) / total
    ).filter(pl.col("count") >= state.min_count)
    series = compute.group_label(table, page, by, state.grids)
    several = compute.kinds(cards) > 1
    table = table.with_columns(
        series=pl.when(series == "all")
        .then(pl.col("statistic"))
        .otherwise(pl.col("statistic") + " · " + series)
        if several
        else series
    )
    name = page.facets[level].title.lower()
    title = f"{state.statistics_label(cards)} by percentile of the {name}{state.when}{_left_out(state, cards)}"
    return figures.curves(
        table,
        "percentile",
        "value",
        title,
        x_label=f"percentile of the {name}",
        x_format=".0%",
        y_format=state.fmt,
    )


# ---------------------------------------------------------------------------
# Chart: the whole distribution over time (quantile, mass, share_between)
# ---------------------------------------------------------------------------


def _over_time(kind: str, table: pl.DataFrame, title: str, **options: Any) -> go.Figure:
    """Draw a table of ``binstats.prep_<kind>_plot`` with ``binstats.charts.plotly_<kind>``; a note if it is empty."""
    from .. import charts  # needs matplotlib, which the other views do not

    if table.is_empty():
        return figures.message(figures.EMPTY)
    draw = {
        "fan": charts.plotly_fan,
        "shares": charts.plotly_shares,
        "heatmap": charts.plotly_heatmap,
        "ridge": charts.plotly_ridge,
    }[kind]
    return draw(table.to_pandas(), title=title, **options)


def _fan_table(state: ViewState) -> tuple[str, pl.DataFrame]:
    return "fan", compute.fan_table(
        state.selection, state.page, quantiles=state.option("quantiles", "many")
    )


def fan(state: ViewState) -> go.Figure:
    """Draw the fan chart of the distribution over time, the selection as one population (as ``binstats.charts.plot_fan``)."""
    content = _content(state)
    return _over_time(
        *_fan_table(state),
        f"Percentiles of {content.axis_label} over time",
        value_fmt=content.format,
    )


def _heatmap_table(state: ViewState) -> tuple[str, pl.DataFrame]:
    return "heatmap", compute.heatmap_table(
        state.selection, state.page, merge=state.merge
    )


def time_by_bins(state: ViewState) -> go.Figure:
    """Draw the density of every period per display bin, all groups together (as ``binstats.charts.plot_heatmap``)."""
    content = _content(state)
    title = f"Distribution of {content.axis_label} over time (all groups together)"
    return _over_time(*_heatmap_table(state), title, value_fmt=content.format)


def _shares_table(state: ViewState) -> tuple[str, pl.DataFrame]:
    return "shares", compute.shares_table(state.selection, state.page)


def band_shares(state: ViewState) -> go.Figure:
    """Draw the shares in the page's bins over time, stacked to one, the selection as one population (as ``binstats.charts.plot_shares``)."""
    title = f"Shares of {_content(state).axis_label} over time"
    return _over_time(*_shares_table(state), title)


def _diverging_table(state: ViewState) -> tuple[str, pl.DataFrame]:
    normalize = state.option("normalize", "self")
    return "shares", compute.shares_table(
        state.selection, state.page, pivot=0.0, normalize=normalize
    )


def diverging_shares(state: ViewState) -> go.Figure:
    """Draw the shares in the page's bins over time, below and above zero, the selection as one population (as ``binstats.charts.plot_shares`` with a pivot)."""
    of = (
        "the period's total"
        if state.option("normalize", "self") == "self"
        else "the first period's total of the same year"
    )
    title = f"Shares of {_content(state).axis_label}, below and above zero (of {of})"
    return _over_time(*_diverging_table(state), title)


def _ridge_table(state: ViewState) -> tuple[str, pl.DataFrame]:
    edges = compute.display_edges(state.page, state.selection)
    lower, upper = compute.display_range(state.page, edges)
    smooth = float(state.option("smooth", 0.0)) * (upper - lower)
    table = compute.ridge_table(
        state.selection, state.page, freq=state.option("freq", "Y"), smooth=smooth
    )
    return "ridge", table


def ridges_over_time(state: ViewState) -> go.Figure:
    """Draw the density per period, one ridge each, the selection as one population (as ``binstats.charts.plot_ridge``)."""
    content = _content(state)
    period = {"Y": "year", "Q": "quarter", "M": "month"}[state.option("freq", "Y")]
    return _over_time(
        *_ridge_table(state),
        f"Density of {content.axis_label}, one ridge per {period}",
        value_fmt=content.format,
    )


# ---------------------------------------------------------------------------
# Chart: comparisons with the reference period (distance, divergence, polarization)
# ---------------------------------------------------------------------------


def distance(state: ViewState) -> go.Figure:
    """Draw how far each period's distribution lies from the reference period's (Kolmogorov-Smirnov, total variation)."""
    table = compute.distance(state.selection, state.page, list(state.by), state.grids)
    title = (
        f"Distance of the distribution of {_content(state).axis_label} to {_ref(state)}"
    )
    return figures.time_series(table, title, time=_time(state), fmt=".2f")


def polarization(state: ViewState) -> go.Figure:
    """Draw the relative polarization against the reference period: overall, lower and upper tail."""
    table = compute.polarization(
        state.selection, state.page, list(state.by), state.grids
    )
    title = (
        f"Polarization of {_content(state).axis_label} against {_ref(state)} (0: none)"
    )
    return figures.time_series(table, title, time=_time(state), fmt=".2f")


# ---------------------------------------------------------------------------
# Chart: decompositions and fixed composition (decompose_*, reweight)
# ---------------------------------------------------------------------------


def _decomposition(state: ViewState, *, shapley: bool) -> go.Figure:
    """Draw the change of the statistic since the reference period: the groups' composition and their own change."""
    groups = _groups(state)
    if not groups:
        return _note(state, "Decomposition")
    # pre-steps and weight only: a decomposition of the statistic itself, not of its post-steps or comparison
    card = state.before_post()
    table = compute.decomposition(
        state.histogram(card, by=()),
        state.page,
        state.stat,
        groups[0],
        state.chosen,
        shapley=shapley,
        params=state.params_of(),
        weight=card.weight,
    )
    if table is None:
        return figures.message(
            "Decomposition: choose a quantile or a mean from stored sums as the statistic."
        )
    group = state.page.facets[groups[0]].title.lower()
    method = " (Shapley)" if shapley else ""
    title = f"Change of the {state.statistics_label((card,)).lower()} since {_ref(state)}, by {group}{method}"
    return figures.contributions(
        table,
        title,
        time=_time(state),
        fmt=figures.finer(state.unit(card, state.stat)[1]),
    )


def decomposition(state: ViewState) -> go.Figure:
    """Draw the statistic's change split into composition and change within the groups (``decompose_quantile`` / ``decompose_mean``)."""
    return _decomposition(state, shapley=False)


def shapley(state: ViewState) -> go.Figure:
    """Draw the same split, symmetric in the order of the parts (``decompose_*_shapley``)."""
    return _decomposition(state, shapley=True)


def fixed(state: ViewState) -> go.Figure:
    """Draw the statistic as it is and with the groups' shares held at the first period (``binstats.reweight``)."""
    groups = _groups(state)
    if not groups:
        return _note(state, "Fixed composition")
    card = state.before_post()  # pre-steps and weight only
    table = compute.fixed_composition(
        state.histogram(card, by=()),
        state.page,
        state.stat,
        groups[0],
        state.chosen,
        params=state.params_of(),
        weight=card.weight,
    )
    title = f"{state.statistics_label((card,))}: as it is and at fixed composition"
    return figures.time_series(
        table, title, time=_time(state), fmt=state.unit(card, state.stat)[1]
    )


def contributions(state: ViewState) -> go.Figure:
    """Draw each group's contribution to the statistic per period: to its level (a sum over groups: exact) or to its change since the reference period (composition and within; a quantile's a counterfactual), the largest groups and the others."""
    groups = _groups(state)
    if not groups:
        return _note(state, "Contributions by group")
    card = state.before_post()  # its weight and pre-steps; its post-steps and comparison are no parts of a group's
    statistic_ = state.page.statistics()[state.stat]
    of = str(state.option("of", "auto"))
    if of == "auto":  # its level where it splits into groups, else its change
        of = "level" if statistic_.split is not None else "change"
    if (of == "level" and statistic_.split is None) or (
        of == "change" and statistic_.split is None and statistic_.decompose is None
    ):
        return figures.message(
            f"Contributions by group: the {statistic_.label.lower()} does not split into groups ({'its level' if of == 'level' else 'its change'}); choose a mean, a ratio, a share or a quantile."
        )
    options = {
        "of": of,
        "part": str(state.option("part", "both")),
        "params": state.params_of(),
        "weight": card.weight,
        "top": int(state.option("top", TOP_GROUPS)),
    }
    table, gap = compute.contributions_by_group(
        state.histogram(card, by=()),
        state.page,
        state.stat,
        groups[0],
        state.chosen,
        state.grids,
        **options,
    )
    group = state.page.facets[groups[0]].title.lower()
    what = "its level" if of == "level" else f"its change since {_ref(state)}"
    fmt = state.unit(card, state.stat)[1]
    approximate = (
        gap == gap
        and gap > 1e-9 * max(1.0, float(table["contribution"].abs().max() or 0.0))  # ty: ignore[invalid-argument-type]  # polars types Series.max as any literal; contributions are floats
        if not table.is_empty()
        else False
    )
    note = (
        f" (the parts approximate it: up to {figures.text(gap, fmt)} apart)"
        if approximate
        else ""
    )
    title = f"{state.statistics_label((card,))}: each {group}'s contribution to {what}{note}"
    return figures.contributions(
        table,
        title,
        time=_time(state),
        fmt=figures.finer(fmt) if of == "change" else fmt,
    )


def variance(state: ViewState) -> go.Figure:
    """Draw the change of the variance since the reference period, within and between the groups (``decompose_variance``)."""
    groups = _groups(state)
    if not groups:
        return _note(state, "Variance within and between")
    table = compute.variance_parts(
        state.selection, state.page, _content(state).axis, groups[0]
    )
    return figures.contributions(
        table,
        f"Change of the variance of {_content(state).axis_label} since {_ref(state)}",
        time=_time(state),
        fmt=".2g",
    )


def inequality(state: ViewState) -> go.Figure:
    """Draw the Theil index within and between the groups (``decompose_inequality``)."""
    groups = _groups(state)
    if not groups:
        return _note(state, "Inequality within and between")
    table = compute.inequality_parts(
        state.selection, state.page, _content(state).axis, groups[0]
    )
    return figures.contributions(
        table,
        f"Theil index of {_content(state).axis_label}: within and between groups",
        time=_time(state),
        fmt=".3f",
    )


def weight_growth(state: ViewState) -> go.Figure:
    """Draw the growth of the total weight since the reference period: each group's contribution (``decompose_growth``)."""
    groups = _groups(state)
    if not groups:
        return _note(state, "Growth by group")
    table = compute.growth_by_group(
        state.selection,
        state.page,
        groups[0],
        state.grids,
        top=int(state.option("top", TOP_GROUPS)),
    )
    title = f"Growth of the {state.page.unit} since {_ref(state)}: each group's contribution"
    return figures.contributions(table, title, time=_time(state), fmt=".1%")


# ---------------------------------------------------------------------------
# Chart: contributions pages
# ---------------------------------------------------------------------------


def _contributions(state: ViewState) -> tuple[pl.DataFrame, int]:
    """Return the parts per period and group, and the series left raw."""
    return compute.contributions(
        state.selection, state.page, list(state.by), state.grids, sa=state.sa
    )


def parts(state: ViewState) -> go.Figure:
    """Draw the parts stacked per period, split by the grouping, with their total."""
    content = contributions_of(state.page)
    table, raw = _contributions(state)
    return figures.contributions(
        table,
        figures.adjusted_title(content.title, state.sa, raw),
        time=_time(state),
        fmt=content.format,
    )


def groups(state: ViewState) -> go.Figure:
    """Draw each group's contribution (its parts added up): the largest and the others."""
    if not state.by:
        return _note(state, "By group")
    content = contributions_of(state.page)
    table, raw = _contributions(state)
    table = compute.top_groups(
        table,
        state.page,
        list(state.by),
        state.grids,
        top=int(state.option("top", TOP_GROUPS)),
    )
    title = figures.adjusted_title(
        f"{content.title}: each group's contribution", state.sa, raw
    )
    return figures.contributions(table, title, time=_time(state), fmt=content.format)


#: The groups drawn in the parts within each group, and the largest groups drawn by group.
WITHIN_PANELS = 6
TOP_GROUPS = 7


def within(state: ViewState) -> go.Figure:
    """Draw the parts within each group, its own total as base (the largest groups)."""
    if not state.by:
        return _note(state, "Parts within each group")
    content = contributions_of(state.page)
    panels_ = int(state.option("panels", WITHIN_PANELS))
    table, raw = compute.contributions_within(
        state.selection,
        state.page,
        list(state.by),
        state.grids,
        sa=state.sa,
        max_panels=panels_,
    )
    title = f"{content.title}: parts within each group (the largest {panels_}), its own total as base"
    return figures.contributions(
        table,
        figures.adjusted_title(title, state.sa, raw),
        time=_time(state),
        fmt=content.format,
    )


def shift(state: ViewState) -> go.Figure:
    """Draw the growth of the mean per unit: the groups' composition and their own change (``decompose_mean``)."""
    if not state.by:
        return _note(state, "Within vs between groups")
    content = contributions_of(state.page)
    table = compute.mean_parts(state.selection, state.page, state.by[0])
    measures = cast("Measures", content.measures)  # offered with measures only
    title = f"Growth of the mean {measures.label}: composition of the groups and change within them"
    return figures.contributions(table, title, time=_time(state), fmt=content.format)


def waterfall(state: ViewState) -> go.Figure:
    """Draw one period's parts as steps from zero to the total."""
    content = contributions_of(state.page)
    table, raw = _contributions(state)
    title = figures.adjusted_title(
        f"{content.title}{state.when}: part by part", state.sa, raw
    )
    return figures.waterfall(
        compute.parts_in_period(table, state.page, state.period),
        content.parts,
        title,
        fmt=content.format,
    )


# ---------------------------------------------------------------------------
# Distribution in a period (mass, cdf, density, boxplot, bins, lorenz, quantile_curves, pair)
# ---------------------------------------------------------------------------


def _compared(state: ViewState) -> list[str]:
    """Return the grouping, with the map's selected regions as groups."""
    by, _ = compute.compare_regions(
        state.page, list(state.by), state.chosen, state.grids
    )
    return by


def shares(state: ViewState) -> go.Figure:
    """Draw the share per bin in the period, one line per group (and selected region)."""
    content = _content(state)
    table = compute.distribution(
        state.selection,
        state.page,
        state.period,
        _compared(state),
        state.grids,
        min_count=state.min_count,
        merge=state.merge,
    )
    outside = compute.beyond(table)  # before merged bins are rescaled
    if not table.is_empty() and not state.merge.inside == state.merge.outside == 1:
        # merged bins are wider: their share per unmerged bin width keeps the heights comparable
        axis = content.axis
        width = pl.col(f"{axis}_hi") - pl.col(f"{axis}_lo")
        unmerged = compute.display_edges(state.page, state.selection)
        finest = min(
            b - a
            for a, b in itertools.pairwise(unmerged)
            if abs(a) != float("inf") and abs(b) != float("inf")
        )
        table = table.with_columns(share=pl.col("share") * finest / width)
    beyond = f"; up to {outside:.1%} beyond the drawn range" if outside >= 0.005 else ""
    width = f" (share per {content.bin_width or 'bin'}{beyond})"
    figure = figures.distribution(
        table,
        f"Distribution of {content.axis_label}{state.when}{width}",
        content.axis_label,
        fmt=content.format,
    )
    return _marked(state, figure, table["x"] if not table.is_empty() else None)


def _marked(state: ViewState, figure: go.Figure, x: pl.Series | None) -> go.Figure:
    """Mark the statistics chosen on a distribution in the period, all groups together: each value a line, each region shaded, within the drawn range ``x``."""
    if x is None or x.is_empty() or not state.cards:
        return figure
    marks = compute.marks(
        state.selection,
        state.page,
        state.period,
        state.cards,
        state.chosen,
        state.steps,
    )
    return figures.mark_statistics(figure, marks, (x.min(), x.max()))  # ty: ignore[invalid-argument-type]  # polars types Series.min as any literal; the axis is numeric


def cdf(state: ViewState) -> go.Figure:
    """Draw the cumulative share in the period, one curve per group."""
    content = _content(state)
    table = compute.cdf(
        state.selection,
        state.page,
        state.period,
        _compared(state),
        state.grids,
        min_count=state.min_count,
    )
    figure = figures.curves(
        table,
        "x",
        "share",
        f"Cumulative distribution of {content.axis_label}{state.when}",
        x_label=content.axis_label,
        x_format=content.format,
        y_format=".0%",
    )
    return _marked(state, figure, table["x"] if not table.is_empty() else None)


def ridges(state: ViewState) -> go.Figure:
    """Draw the density in the period, one ridge per group, its mode marked."""
    content = _content(state)
    edges = compute.display_edges(state.page, state.selection)
    lower, upper = compute.display_range(state.page, edges)
    smooth = float(state.option("smooth", 0.0)) * (
        upper - lower
    )  # a share of the drawn range, in units of the axis
    curve, peaks = compute.density(
        state.selection,
        state.page,
        state.period,
        _compared(state),
        state.grids,
        smooth=smooth,
        min_count=state.min_count,
    )
    return figures.ridges(
        curve,
        peaks,
        f"Density of {content.axis_label}{state.when}",
        content.axis_label,
        fmt=content.format,
    )


def boxplot(state: ViewState) -> go.Figure:
    """Draw a box per group in the period: quartiles, whiskers and mean."""
    content = _content(state)
    table = compute.boxplot(
        state.selection,
        state.page,
        state.period,
        _compared(state),
        state.grids,
        min_count=state.min_count,
    )
    return figures.boxes(
        table,
        f"{content.axis_label.capitalize()} by group{state.when}",
        content.axis_label,
        fmt=content.format,
    )


#: The adaptive histogram's bins hold at least this share of the period's weight.
MIN_BIN_SHARE = 0.01


def histogram(state: ViewState) -> go.Figure:
    """Draw the period's distribution as bars on bins merged to at least 1% of the weight each (``min_weight_edges``, ``bins``)."""
    content = _content(state)
    in_period = data.in_period(state.selection, state.page, state.period)
    if in_period.is_empty():
        return figures.message(figures.EMPTY)
    share = float(state.option("min_share", MIN_BIN_SHARE))
    table = compute.bins(
        state.selection,
        state.page,
        state.period,
        share * in_period[state.page.weight].sum(),  # ty: ignore[unsupported-operator]  # polars types Series.sum as any literal; the weight is numeric
    )
    title = f"Distribution of {content.axis_label}{state.when}: bins of at least {share:.1%} each"
    figure = figures.histogram_bars(
        table, content.axis, title, content.axis_label, fmt=content.format
    )
    if table.is_empty():
        return figure
    finite = [
        v
        for v in [
            *table[f"{content.axis}_lo"].to_list(),
            *table[f"{content.axis}_hi"].to_list(),
        ]
        if v is not None and abs(v) != float("inf")
    ]
    return _marked(state, figure, pl.Series(finite) if finite else None)


def lorenz(state: ViewState) -> go.Figure:
    """Draw the Lorenz curve in the period: the share of the axis's total held by the lowest share of the counts (``binstats.lorenz`` weighs by the count)."""
    content = _content(state)
    curve, ratios = compute.lorenz(
        state.selection, state.page, state.period, _compared(state), state.grids
    )
    note = ""
    if not ratios.is_empty() and "s80_s20_lower" in ratios.columns:
        note = f" (S80/S20 from {ratios['s80_s20_lower'][0]:.2f})"
    return figures.curves(
        curve,
        "q",
        "lorenz",
        f"Lorenz curve of {content.axis_label}{state.when}{note}",
        x_label="share of the counts, lowest first",
        x_format=".0%",
        y_format=".0%",
        diagonal=True,
    )


def joint(state: ViewState) -> go.Figure:
    """Draw the distribution within each bin of another interval facet: rows its bins, colour the share."""
    page, content = state.page, _content(state)
    others = [a for a in state.by if page.facets[a].is_interval] or [
        a for a, f in page.facets.items() if f.is_interval
    ]
    other = others[0]
    table = compute.joint(
        state.selection, page, state.period, other, state.grids, merge=state.merge
    )
    title = f"Distribution of {content.axis_label} by {page.facets[other].title.lower()}{state.when} (shares per row)"
    return figures.heatmap(table, "x", "row", "share", title, y_label="")


def quantile_curves(state: ViewState) -> go.Figure:
    """Draw each percentile's change since the reference period, in the period (a growth incidence curve)."""
    content = _content(state)
    table = compute.quantile_curves(
        state.selection, state.page, state.period, _compared(state), state.grids
    )
    title = f"Change of each percentile of {content.axis_label} since {_ref(state)}{state.when}"
    return figures.curves(
        table,
        "q",
        "difference",
        title,
        x_label="percentile",
        x_format=".0%",
        y_format=content.format,
    )


def change(state: ViewState) -> go.Figure:
    """Draw each bin's share in the period against the reference period (``binstats.pair``)."""
    content = _content(state)
    table = compute.change_of_shares(
        state.selection, state.page, state.period, merge=state.merge
    )
    title = f"Distribution of {content.axis_label}{state.when} against {_ref(state)}"
    return figures.change_bars(table, title, content.axis_label, fmt=content.format)


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------


def _axis(state: ViewState) -> str:
    """Return the facet of the map's regions."""
    return map_of(state.page).axis


def _regions(state: ViewState) -> pl.DataFrame:
    """Return the histogram with every facet applied but the map's own: every region, the rest filtered."""
    return state.without(_axis(state))


def _map_title(state: ViewState, what: str) -> str:
    """Return the title of a map of ``what``."""
    region = state.page.facets[_axis(state)].title.lower()
    return f"{what} by {region}{state.when}"


def _latest(state: ViewState) -> pl.DataFrame:
    """Return the shown card's first statistic per region in the period (``compute.regional``): its steps and comparison per region."""
    return state.regional(state.first)


def _map_options(state: ViewState) -> dict:
    """Return the options every map figure takes: the geography and the selected regions."""
    return {"geography": map_of(state.page).geography, "selected": list(state.selected)}


def _map_note(state: ViewState) -> go.Figure | None:
    """Return a note where the shown card's comparison gives a region more than one value (None: it does not)."""
    problem = compute.map_problem(state.page, state.first)
    return figures.message(problem) if problem else None


def colour(state: ViewState) -> go.Figure:
    """Colour each region by the statistic."""
    if note := _map_note(state):
        return note
    return figures.map_colour(
        _latest(state),
        _axis(state),
        _map_title(state, state.statistic_label),
        fmt=state.fmt,
        **_map_options(state),
    )


def diverging(state: ViewState) -> go.Figure:
    """Colour each region by its gap to all regions together."""
    card = state.as_drawn(dataclasses.replace(state.first, stats=(state.stat,)), by=())
    if problem := compute.map_problem(state.page, card, pooled=True):
        return figures.message(problem)
    if state.post() or compute.comparison_of(
        card, state.comparers
    ):  # over time: all regions' series, at the period
        over_time = state.card_series(card, without=(_axis(state),))
        whole = (
            over_time.filter(pl.col(_time(state)) == data.date(state.period))
            if state.page.time is not None
            else over_time
        )
    else:
        # the period after a pre-step that needs every period (a fixed composition)
        in_period = compute.card_histogram(
            _regions(state),
            state.page,
            card,
            state.chosen,
            state.steps,
            period=state.period or None,
        )
        whole = compute.statistic(
            in_period,
            state.page,
            state.stat,
            [],
            state.chosen,
            state.params_of(),
            weight=card.weight,
        )
    if whole.is_empty():
        return figures.message(figures.EMPTY)
    reference = compute.middle_part(whole)["value"][0]  # one row: all regions together
    title = _map_title(state, state.statistic_label)
    return figures.map_colour(
        _latest(state),
        _axis(state),
        title,
        reference=reference,
        fmt=state.fmt,
        **_map_options(state),
    )


def circles(state: ViewState) -> go.Figure:
    """Draw a circle per region: size the weight, colour the statistic."""
    if note := _map_note(state):
        return note
    return figures.map_circles(
        _latest(state),
        _axis(state),
        _map_title(state, state.statistic_label),
        fmt=state.fmt,
        **_map_options(state),
    )


def bars(state: ViewState) -> go.Figure:
    """Draw small bars per region: the shares in the page's bands."""
    table = compute.regional_bands(_regions(state), state.page, state.period)
    return figures.map_bars(
        table, _axis(state), _map_title(state, "Shares"), **_map_options(state)
    )


def tiles(state: ViewState) -> go.Figure:
    """Draw a tile per region with its time series."""
    axis = _axis(state)
    card = state.as_drawn(
        dataclasses.replace(state.first, stats=(state.stat,)), by=(axis,)
    )
    if problem := compute.map_problem(state.page, card):
        return figures.message(problem)
    series = state.card_series(card, without=(axis,))
    return figures.map_tiles(
        series,
        _latest(state),
        axis,
        _map_title(state, state.statistic_label),
        fmt=state.fmt,
        **_map_options(state),
    )


def region_distance(state: ViewState) -> go.Figure:
    """Colour each region by how far its distribution lies from all regions pooled (Kolmogorov-Smirnov)."""
    table = compute.regional_distance(_regions(state), state.page, state.period)
    title = _map_title(
        state,
        f"Distance of the distribution of {_content(state).axis_label} to all regions",
    )
    return figures.map_colour(
        table, _axis(state), title, fmt=".2f", **_map_options(state)
    )


def arrows(state: ViewState) -> go.Figure:
    """Draw the largest flows as curved arrows over the regions' net inflow."""
    axis = _axis(state)
    table, title = _pairs(state)
    net = compute.net_flows(table, list(state.page.values(axis, state.grids))).rename(
        {"region": axis}
    )
    return figures.map_flows(
        table, net, axis, title, top=int(state.option("top", 30)), **_map_options(state)
    )


# ---------------------------------------------------------------------------
# Flows
# ---------------------------------------------------------------------------


def _pairs(state: ViewState, *, within: bool = False) -> tuple[pl.DataFrame, str]:
    """Return the weight between origins and destinations (both facets left out) and the flows' title."""
    page = state.page
    origin, destination = flows_of(page).origin, flows_of(page).destination
    table = compute.flows(
        state.without(origin, destination), page, state.period, within=within
    )
    title = f"{page.unit.capitalize()} from {page.facets[origin].title.lower()} to {page.facets[destination].title.lower()}{state.when}"
    return table, title


def matrix(state: ViewState) -> go.Figure:
    """Draw every origin and destination as a matrix, staying within included."""
    table, title = _pairs(state, within=True)
    return figures.map_matrix(
        table,
        title,
        labels=state.page.values(flows_of(state.page).destination, state.grids),
    )


def sankey(state: ViewState) -> go.Figure:
    """Draw the largest flows as a Sankey diagram."""
    table, title = _pairs(state)
    return figures.map_sankey(
        table,
        title,
        labels=state.page.values(flows_of(state.page).destination, state.grids),
        top=int(state.option("top", 40)),
    )


# ---------------------------------------------------------------------------
# Weights and data
# ---------------------------------------------------------------------------


def weights(state: ViewState) -> go.Figure:
    """Draw the weight per period and group (per group without a time axis)."""
    page = state.page
    if page.time is None:
        table = compute.labelled(
            state.selection.group_by(
                compute.key_columns(state.selection, list(state.by))
            )
            .agg(pl.col(page.weight).sum().alias("value"))
            .with_columns(count=pl.col("value")),
            page,
            list(state.by),
            state.grids,
            [],
        )
        return figures.group_bars(
            table, f"{page.unit.capitalize()} by group", fmt=",.0f"
        )
    table = compute.counts(state.selection, page, list(state.by), state.grids)
    return figures.counts(table, page.unit, time=page.time.name)


def describe(state: ViewState) -> go.Figure:
    """Show the histogram's axes and measures, and the display edges no group can split exactly (``describe``, ``unresolved``)."""
    page = state.page
    table = compute.described(state.h)
    note = ""
    if isinstance(page.content, Distribution):
        edges = compute.unresolved(state.selection, page, [], merge=state.merge)
        note = (
            f"Display edges inside a stored bin (shares there are spread): {', '.join(f'{e:g}' for e in edges[:8])}"
            if edges
            else "Every display edge is a stored edge."
        )
    return figures.table_figure(
        table, "The histogram (after the presets, on the chosen grids)", note=note
    )


# ---------------------------------------------------------------------------
# The default slots and views
# ---------------------------------------------------------------------------


def _needs(*names: str) -> frozenset[str]:
    """Return a set of facts."""
    return frozenset(names)


def _top(default: int, label: str = "Largest groups drawn", most: int = 15) -> Control:
    """Return a view's control of how many of the largest items it draws."""
    return Control("top", label, "slider", default, min=3, max=most, step=1)


_D = ("distribution",)
_DT = ("distribution", "time")
_C = ("contributions", "time")

#: The slots, in page order: label and figure height.
SLOTS: Mapping[str, Slot] = {
    "map": Slot("Map", "60vh"),
    "chart": Slot("Chart", "55vh"),
    "distribution": Slot("Distribution", "50vh"),
    "flows": Slot("Flows", "60vh"),
    "weights": Slot("Weights", "28vh"),
    "data": Slot("Data", "34vh"),
}

#: The views per slot.
VIEWS: Mapping[str, Mapping[str, View]] = {
    "chart": {
        "lines": View("Lines over time", _needs(*_DT), lines),
        "panels": View("One chart per group", _needs(*_DT), panels),
        "time_by_group": View("Heatmap: time by group", _needs(*_DT), time_by_group),
        "fan": View(
            "Fan: percentiles over time",
            _needs(*_DT),
            fan,
            (
                Control(
                    "quantiles",
                    "Percentiles",
                    "radio",
                    "many",
                    {
                        "many": "Many (10 to 90)",
                        "narrow": "Narrow (25 to 75)",
                        "quartiles": "Quartiles",
                    },
                ),
            ),
            export=_fan_table,
        ),
        "time_by_bins": View(
            "Heatmap: distribution over time",
            _needs(*_DT),
            time_by_bins,
            export=_heatmap_table,
        ),
        "band_shares": View(
            "Shares in the bins over time",
            _needs(*_DT, "shares"),
            band_shares,
            export=_shares_table,
        ),
        "diverging": View(
            "Shares in the bins around zero",
            _needs(*_DT, "shares", "around_zero"),
            diverging_shares,
            (
                Control(
                    "normalize",
                    "Shares of",
                    "radio",
                    "self",
                    {
                        "self": "Each period's total",
                        "base": "First period of the same year",
                    },
                ),
            ),
            export=_diverging_table,
        ),
        "ridges_over_time": View(
            "Ridges over time",
            _needs(*_DT),
            ridges_over_time,
            (
                Control(
                    "freq",
                    "One ridge per",
                    "radio",
                    "Y",
                    {"Y": "Year", "Q": "Quarter", "M": "Month"},
                ),
                Control(
                    "smooth",
                    "Smoothing (share of the drawn range)",
                    "slider",
                    0.0,
                    min=0.0,
                    max=0.05,
                    step=0.005,
                ),
            ),
            export=_ridge_table,
        ),
        "scatter": View("Groups: level and change", _needs(*_DT), scatter),
        "group_bars": View("Bars by group (in the period)", _needs(*_D), group_bars),
        "by_percentile": View(
            "By percentile of the level", _needs(*_D, "level"), by_percentile
        ),
        "distance": View("Distance to the reference period", _needs(*_DT), distance),
        "polarization": View(
            "Polarization against the reference period", _needs(*_DT), polarization
        ),
        "decomposition": View(
            "Decomposition: composition and within",
            _needs(*_DT, "pooled"),
            decomposition,
        ),
        "shapley": View("Decomposition (Shapley)", _needs(*_DT, "pooled"), shapley),
        "fixed": View("Fixed composition", _needs(*_DT, "pooled"), fixed),
        "contributions": View(
            "Contributions by group",
            _needs(*_DT, "pooled", "groups"),
            contributions,
            (
                Control(
                    "of",
                    "Contributions to",
                    "radio",
                    "auto",
                    {
                        "auto": "Its level where it splits, else its change",
                        "level": "Its level",
                        "change": "Its change since the reference period",
                    },
                ),
                Control(
                    "part",
                    "Parts of the change",
                    "radio",
                    "both",
                    {
                        "both": "Composition and within",
                        "composition": "Composition (the groups' shares)",
                        "within": "Within the groups",
                    },
                    when=("of", ("change", "auto")),
                ),
                _top(TOP_GROUPS),
            ),
        ),
        "variance": View(
            "Variance within and between groups",
            _needs(*_DT, "pooled", "variance"),
            variance,
        ),
        "inequality": View(
            "Theil index within and between groups",
            _needs(*_DT, "pooled", "theil"),
            inequality,
        ),
        "weight_growth": View(
            "Growth of the weight by group",
            _needs(*_DT, "pooled", "groups"),
            weight_growth,
            (_top(TOP_GROUPS),),
        ),
        "parts": View("Parts", _needs(*_C), parts),
        "groups": View(
            "By group: each group's contribution",
            _needs(*_C),
            groups,
            (_top(TOP_GROUPS),),
        ),
        "within": View(
            "Parts within each group (own base)",
            _needs(*_C),
            within,
            (
                Control(
                    "panels",
                    "Groups drawn",
                    "slider",
                    WITHIN_PANELS,
                    min=2,
                    max=12,
                    step=1,
                ),
            ),
        ),
        "shift": View(
            "Mean per unit: composition and within", _needs(*_C, "measures"), shift
        ),
        "waterfall": View("Waterfall: one period part by part", _needs(*_C), waterfall),
    },
    "distribution": {
        "shares": View("Shares per bin", _needs(*_D), shares),
        "histogram": View(
            "Histogram: bins of a minimum weight",
            _needs(*_D),
            histogram,
            (
                Control(
                    "min_share",
                    "Each bin at least this share",
                    "slider",
                    MIN_BIN_SHARE,
                    min=0.005,
                    max=0.05,
                    step=0.005,
                ),
            ),
        ),
        "cdf": View("Cumulative distribution", _needs(*_D), cdf),
        "ridges": View(
            "Density ridges",
            _needs(*_D),
            ridges,
            (
                Control(
                    "smooth",
                    "Smoothing (share of the drawn range)",
                    "slider",
                    0.0,
                    min=0.0,
                    max=0.05,
                    step=0.005,
                ),
            ),
        ),
        "boxplot": View("Boxplot by group", _needs(*_D), boxplot),
        "joint": View(
            "Joint: by another interval facet", _needs(*_D, "interval_facet"), joint
        ),
        "quantile_curves": View(
            "Change of each percentile", _needs(*_DT), quantile_curves
        ),
        "change": View("Against the reference period", _needs(*_DT), change),
        "lorenz": View("Lorenz curve", _needs(*_D, "positive"), lorenz),
    },
    "map": {
        "colour": View("Colour", _needs(*_D, "map"), colour),
        "diverging": View("Colour vs all regions", _needs(*_D, "map"), diverging),
        "circles": View("Circles: size = weight", _needs(*_D, "map"), circles),
        "bars": View("Bars: shares in the bands", _needs(*_D, "map", "bands"), bars),
        "tiles": View("Tile grid with time series", _needs(*_DT, "map"), tiles),
        "distance": View(
            "Distance to all regions", _needs(*_D, "map"), region_distance
        ),
        "arrows": View(
            "Flows: arrows on the map",
            _needs("map_flows"),
            arrows,
            (_top(30, "Largest flows drawn", 80),),
        ),
    },
    "flows": {
        "matrix": View("Every pair (matrix)", _needs("flows"), matrix),
        "sankey": View(
            "Origins to destinations (Sankey)",
            _needs("flows"),
            sankey,
            (_top(40, "Largest flows drawn", 80),),
        ),
    },
    "weights": {
        "weights": View("Weight per point", _needs(), weights),
    },
    "data": {
        "describe": View("The histogram", _needs(), describe),
    },
}


def merged(
    extra: Mapping[str, Mapping[str, View]] | None,
) -> dict[str, dict[str, View]]:
    """Return the default views with ``extra`` added (a new slot key adds a slot; a view of the same key replaces it)."""
    registry = {slot: dict(views) for slot, views in VIEWS.items()}
    for slot, views in (extra or {}).items():
        registry.setdefault(slot, {}).update(views)
    return registry
