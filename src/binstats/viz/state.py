"""A page's state from the controls' values, and the selection after a click: pure functions, no Dash.

The callbacks (``callbacks``) pass the controls' raw values; everything they mean is
decided here, so it can be tested without a browser. A view draws from a ``ViewState``.
"""

import functools
from collections.abc import Callable, Hashable, Mapping, MutableMapping
from dataclasses import dataclass, field, replace
from typing import Any, TypeVar

import polars as pl

from . import comparers as comparers_
from . import compute, data, keys, levels, spec
from . import steps as steps_
from .compute import NO_MERGE, Merge
from .spec import Card, Comparer, Page, Reference, Step

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Facet checklists: one per grid of an interval facet, values held as strings
# ---------------------------------------------------------------------------


def encode(value: object) -> str:
    """Return a facet value as the string a checklist holds (JSON keeps no float or bool keys)."""
    return repr(value)


def decode(
    page: Page, axis: str, grids: Mapping[str, str], checked: list[str] | None
) -> list:
    """Return the facet values of the checked strings (unknown strings are ignored)."""
    known = {encode(v): v for v in page.values(axis, grids)}
    decoded = [known[s] for s in checked or [] if s in known]
    return decoded


def slots(page: Page) -> list[tuple[str, str | None]]:
    """Return every facet checklist: ``(axis, grid)``, one per grid of an interval axis.

    Each grid has its own checklist (shown when its grid is chosen), so a checklist's
    options never change in number (Dash leaves added component labels empty).
    """
    pairs = [
        (axis, grid)
        for axis, facet in page.facets.items()
        for grid in (list(spec.grids_of(facet)) if facet.is_interval else [None])
    ]
    return pairs


def slot_key(axis: str, grid: str | None) -> str:
    """Return a checklist's key: the axis and, for an interval axis, the grid."""
    return f"{axis}|{grid or ''}"


# ---------------------------------------------------------------------------
# The view state
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ViewState:
    """A page's state, as a view sees it.

    - ``h``: the histogram after the presets, on the chosen grids, no facet applied;
      ``on_grids(grids)`` returns it on other grids (same presets); ``selection``: with
      every facet applied (computed once);
    - ``chosen``: each facet's selected values; ``grids``: each interval facet's grid;
    - ``by``: the page's grouping (axes always grouped first); ``cards``: the composed
      series (a distribution page), each resolved against the page's settings
      (``cascade``); ``stat``: the first card's first statistic, for views that show one;
      ``steps``: the steps the page offers, in order; ``period``: ``YYYY-MM-DD`` (empty
      without a time axis); ``sa``: the page's seasonal adjustment; ``min_count``: the
      smallest weight drawn; ``selected``: the regions selected on the map (empty when
      all are);
    - ``merge``: the neighbouring display bins merged, inside a range of the axis and
      beyond it;
    - ``options``: the drawn view's own controls (``View.controls``), by key;
      ``option(key, default)`` reads one;
    - ``memo``: results shared by the page's slots (``data.remember``), keyed after
      ``ident`` (the presets, grids and facets' choice): ``remembered``;
    - ``comparers``: the comparers the cards may use; ``shown``: the number of the card
      the views that show one value draw (``first``; card 0 if it is off).
    """

    page: Page
    h: pl.DataFrame
    on_grids: Callable[[Mapping[str, str]], pl.DataFrame]
    chosen: Mapping[str, list]
    grids: Mapping[str, str]
    by: tuple[str, ...]
    cards: tuple[Card, ...]
    period: str
    sa: bool
    min_count: int
    selected: tuple = ()
    steps: Mapping[str, Step] = field(default_factory=dict)
    merge: Merge = NO_MERGE
    options: Mapping[str, Any] = field(default_factory=dict)
    memo: MutableMapping = field(default_factory=dict)
    ident: tuple = ()
    comparers: Mapping[str, Comparer] = field(
        default_factory=lambda: dict(comparers_.COMPARERS)
    )
    shown: int = 0

    def _of_cards(self, *key: Hashable) -> tuple:
        """Return a memo key of a result computed from the cards: every card that is on (one may be compared with another) and the reference period, then ``key``."""
        ref = self.page.time.ref_label if self.page.time is not None else None
        return (repr(self.cards), ref, *key)

    def remembered(self, key: Hashable, compute: Callable[[], T]) -> T:
        """Return a result of this state kept in the page's memo under ``key`` (and the state's ``ident``), else compute and keep it."""
        return data.remember(self.memo, (self.ident, key), compute)

    def option(self, key: str, default: object = None) -> Any:
        """Return one of the view's own controls' values (``default`` if it has none)."""
        value = self.options.get(key)
        return default if value is None else value

    @property
    def first(self) -> Card:
        """Return the card the views that show one value draw: card ``shown`` if it is on, else the first."""
        return next(
            (card for card in self.cards if card.number == self.shown), self.cards[0]
        )

    @property
    def stat(self) -> str:
        """Return the shown card's first statistic (empty on a page of contributions)."""
        return self.first.stats[0] if self.cards else ""

    def params_of(self, stat: str | None = None) -> dict[str, object]:
        """Return a statistic's parameters in the first card (its first statistic's if None)."""
        return dict(self.first.params.get(stat or self.stat, {})) if self.cards else {}

    def post(self, card: Card | None = None) -> list[tuple[Step, Mapping]]:
        """Return a card's post-steps (the first card's if None) with their parameters, in order."""
        return [
            (step, params)
            for _, step, params in compute.chosen_steps(
                card or self.first, self.steps, "post"
            )
        ]

    def histogram(
        self,
        card: Card | None = None,
        h: pl.DataFrame | None = None,
        *,
        by: tuple[str, ...] | None = None,
    ) -> pl.DataFrame:
        """Return the selection (or ``h``) after a card's pre-steps (the first card's if None).

        ``by``: the grouping the view computes the statistic by (None: the card's); a
        pre-step works per group of it (and period), so the same card gives the same
        numbers in every view of that grouping.
        """
        return compute.card_histogram(
            self.selection if h is None else h,
            self.page,
            self.as_drawn(card, by),
            self.chosen,
            self.steps,
        )

    def as_drawn(
        self, card: Card | None = None, by: tuple[str, ...] | None = None
    ) -> Card:
        """Return a card (the shown card's if None) grouped as the view draws it (``by``; None: its own), its comparison's facet added (``comparers.grouped``)."""
        return comparers_.grouped(card or self.first, by)

    @functools.cached_property
    def selection(self) -> pl.DataFrame:
        """Return the histogram with every facet applied (kept for the page's other slots)."""
        return self.remembered(
            "selection", lambda: data.select(self.h, self.page, self.chosen)
        )

    def without(self, *axes: str) -> pl.DataFrame:
        """Return the histogram with every facet applied except those of ``axes``."""
        return self.remembered(
            ("without", axes),
            lambda: data.select(self.h, self.page, self.chosen, skip=axes),
        )

    def population(self, *skip: str) -> Callable[[str], pl.DataFrame]:
        """Return the histogram without the facets of ``skip`` and of an axis, as a function of the axis: a group reference's population."""
        return lambda axis: self.without(*skip, axis)

    def _options(self, without: tuple[str, ...] = ()) -> dict[str, Any]:
        """Return what every card computation of the state takes: the steps, comparers, the cards that are on, the population of group references."""
        return {
            "steps": self.steps,
            "comparers": self.comparers,
            "available": self.cards,
            "population": self.population(*without),
        }

    def series(
        self, cards: tuple[Card, ...], *, without: tuple[str, ...] = ()
    ) -> tuple[pl.DataFrame, int]:
        """Return the cards' statistics over time (``compute.series``) on the selection (or without the facets ``without``), kept for the page's other slots."""
        h = self.without(*without) if without else self.selection
        options: dict[str, Any] = {
            **self._options(without),
            "min_count": self.min_count,
        }
        return self.remembered(
            self._of_cards("series", repr(cards), without, self.min_count),
            lambda: compute.series(
                h, self.page, cards, self.chosen, self.grids, **options
            ),
        )

    def by_group(
        self,
        cards: tuple[Card, ...],
        *,
        by: tuple[str, ...] | None = None,
        h: pl.DataFrame | None = None,
        source: Hashable = None,
    ) -> pl.DataFrame:
        """Return the cards' statistics per group in the period (``compute.cards_by_group``) on the selection (or ``h``, named ``source``), kept for the page's other slots."""
        found = self.selection if h is None else h
        options: dict[str, Any] = {
            **self._options(),
            "min_count": self.min_count,
            "by": by,
        }
        key = self._of_cards(
            "by_group", repr(cards), by, source, self.period, self.min_count
        )
        return self.remembered(
            key,
            lambda: compute.cards_by_group(
                found, self.page, cards, self.period, self.chosen, self.grids, **options
            ),
        )

    def regional(self, card: Card) -> pl.DataFrame:
        """Return a card's first statistic per region in the period (``compute.regional``), every region (the map's facet left out), kept for the page's other slots."""
        axis = spec.map_of(self.page).axis
        options: dict[str, Any] = {
            **self._options((axis,)),
            "min_count": self.min_count,
        }
        key = self._of_cards("regional", repr(card), self.period, self.min_count)
        return self.remembered(
            key,
            lambda: compute.regional(
                self.without(axis), self.page, card, self.period, self.chosen, **options
            ),
        )

    def card_series(self, card: Card, *, without: tuple[str, ...] = ()) -> pl.DataFrame:
        """Return one card's statistics over time (``compute.card_series``, its references grouped as it is), on the selection without the facets ``without``, kept for the page's other slots."""
        h = self.without(*without) if without else self.selection

        def compute_() -> pl.DataFrame:
            others = compute.references(
                h,
                self.page,
                [card],
                self.cards,
                self.chosen,
                self.grids,
                by=card.by,
                steps=self.steps,
                comparers=self.comparers,
            )
            options: dict[str, Any] = {
                "steps": self.steps,
                "comparers": self.comparers,
                "population": self.population(*without),
                "min_count": self.min_count,
            }
            return compute.card_series(
                h,
                self.page,
                card,
                self.chosen,
                self.grids,
                prefix=False,
                others=others,
                **options,
            )[0]

        return self.remembered(
            self._of_cards("card_series", repr(card), without, self.min_count), compute_
        )

    def unit(self, card: Card, stat: str) -> tuple[str, str]:
        """Return the unit and number format of a card's statistic after its steps and comparison."""
        return compute.card_unit(self.page, card, stat, self.steps, self.comparers)

    def kind_names(self, cards: tuple[Card, ...] | None = None) -> list[str]:
        """Return the name of every statistic of the cards (all if None), with its steps."""
        return [
            compute.kind_name(
                self.page, card, stat, self.steps, self.chosen, self.comparers
            )
            for card in cards or self.cards
            for stat in card.stats
        ]

    @property
    def statistic_label(self) -> str:
        """Return the first card's first statistic's name with its steps, and the axis where it is a statistic of it."""
        return self.statistics_label((self.first_only(),))

    def first_only(self) -> Card:
        """Return the shown card with its first statistic only."""
        return replace(self.first, stats=(self.stat,))

    def before_post(self) -> Card:
        """Return the shown card's first statistic with its weight and pre-steps only: what a view that takes no post-steps or comparison draws (decompositions)."""
        return replace(self.first_only(), post=(), compare=None, against=None)

    def statistics_label(self, cards: tuple[Card, ...] | None = None) -> str:
        """Return the names of the cards' statistics (all cards if None), with the axis where all are statistics of it."""
        cards = cards or self.cards
        names = self.kind_names(cards)
        label = (
            names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        )
        of_axis = all(
            self.page.statistics()[s].of_axis and self.unit(card, s)[0] == "axis"
            for card in cards
            for s in card.stats
        )
        return (
            f"{label} of {spec.distribution_of(self.page).axis_label}"
            if of_axis
            else label
        )

    def same_unit(self) -> tuple[Card, ...]:
        """Return the cards with only their statistics in the first one's unit (those one axis can show)."""
        first = self.unit(self.first, self.stat)[0]
        kept = [
            replace(
                card,
                stats=tuple(s for s in card.stats if self.unit(card, s)[0] == first),
            )
            for card in self.cards
        ]
        return tuple(card for card in kept if card.stats)

    @property
    def fmt(self) -> str:
        """Return the number format of the first statistic after its steps."""
        return self.unit(self.first, self.stat)[1]

    @property
    def when(self) -> str:
        """Return the period as titles print it, with a leading comma (empty for a cross-section)."""
        printed = self.page.period(self.period)
        return f", {printed}" if printed else ""


def chosen_of(
    page: Page, grids: Mapping[str, str], checked: list[list[str] | None]
) -> dict[str, list]:
    """Return each facet's selected values: those of its checklist on the chosen grid.

    ``checked`` holds every checklist's values, in the order of ``slots(page)``.
    """
    by_key = dict(zip([slot_key(a, g) for a, g in slots(page)], checked, strict=True))
    return {
        axis: decode(page, axis, grids, by_key[slot_key(axis, grids.get(axis))])
        for axis in page.facets
    }


def grids_of(page: Page, values: Mapping[str, Any]) -> dict[str, str]:
    """Return each interval facet's grid: its control's value, else its first grid."""
    return {
        axis: values.get(keys.grid(axis)) or grid
        for axis, grid in page.default_grids().items()
    }


def presets_of(page: Page, values: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    """Return each preset's chosen option as ``(key, option)`` pairs: its control's value, else its default."""
    return tuple(
        (key, values.get(keys.preset(key)) or preset.default)
        for key, preset in page.presets.items()
    )


def _reference(page: Page, values: Mapping[str, Any], i: int) -> Reference | None:
    """Return card ``i``'s reference from its controls (None: no comparison)."""
    along = values.get(keys.card(i, "along"))
    level = values.get(keys.level(i, along)) if along else None
    known = (
        {str(v): v for v in (page.facets[along].labels or {})}
        if along is not None and along in page.facets
        else {}
    )
    return comparers_.reference(
        page, values.get(keys.card(i, "against")), along, known.get(level, level)
    )


def cards_of(
    page: Page, values: Mapping[str, Any], steps: Mapping[str, Step], most: int
) -> tuple[Card, ...]:
    """Return the cards as the controls set them, unresolved (``Card.by`` None: the page's grouping), each with its number.

    Card 0 is always on; card ``i`` while its switch ``card:<i>:on`` is. Without any
    card control (the group dropped), the page's cards, or one card of its statistic.
    """
    if not any(keys.is_card(key) for key in values):
        content = spec.distribution_of(page)
        found = tuple(content.cards) or (Card(stats=(content.stat,)),)
        return tuple(replace(card, number=i) for i, card in enumerate(found))
    statistics, found = page.statistics(), []
    for i in range(most):
        if i > 0 and not values.get(keys.card(i, "on")):
            continue
        stats = tuple(
            s for s in values.get(keys.card(i, "stat")) or () if s in statistics
        ) or (spec.distribution_of(page).stat,)
        card = Card(
            stats=stats,
            params={s: keys.under(values, keys.param(i, s, "")) for s in stats},
            by=tuple(values.get(keys.card(i, "by")) or ())
            if values.get(keys.card(i, levels.own("by")))
            else None,
            pre=tuple(k for k in values.get(keys.card(i, "pre")) or () if k in steps),
            post=tuple(k for k in values.get(keys.card(i, "post")) or () if k in steps),
            step_params={k: keys.under(values, keys.step(i, k, "")) for k in steps},
            weight=values.get(keys.card(i, "weight")) or None,
            compare=values.get(keys.card(i, "compare")) or None,
            against=_reference(page, values, i),
            number=i,
        )
        found.append(card)
    return tuple(found)


def cascade(
    page: Page, card: Card, settings: Mapping[str, Any], steps: Mapping[str, Step]
) -> Card:
    """Return a card resolved against the chart's settings (the page's with the chart's own over them): its own grouping or theirs, their seasonal adjustment added to its post-steps, its group comparison's facet added to its grouping.

    ``settings``: the chart's values, ``by`` (the axes always grouped first) and ``sa``
    among them. The axes the page always groups by come first.
    """
    by = tuple(settings.get("by", ()) if card.by is None else card.by)
    grouping = (*page.always_by, *(a for a in by if a not in page.always_by))
    seasonal = steps_.SEASONAL
    post = (
        (seasonal, *card.post)
        if settings.get("sa") and seasonal in steps and seasonal not in card.post
        else card.post
    )
    # the card's effective grouping, decided once: with its group comparison's facet
    return comparers_.grouped(replace(card, by=tuple(grouping), post=post))


def view_state(
    page: Page,
    prepare: Callable[[tuple, tuple], pl.DataFrame],
    values: Mapping[str, Any],
    checked: list[list[str] | None],
    *,
    options: Mapping[str, Any] | None = None,
    steps: Mapping[str, Step] | None = None,
    most: int = 4,
    memo: MutableMapping | None = None,
    slot: str | None = None,
) -> ViewState:
    """Return the state a view draws from, given the controls' values (``controls.coerce``) and the facets' checked values.

    A control a page does not have (a group dropped) takes the page's default.
    ``options``: the drawn view's own controls, by their own keys; ``steps``: the steps
    the page offers; ``most``: the number of cards; ``memo``: results shared by the
    page's slots; ``slot``: the
    chart drawn, whose own settings override the page's (``levels.overrides``).
    """
    steps = dict(steps or {})
    if slot:  # the chart's own settings over the page's
        values = {**values, **levels.overrides(values, keys.plot(slot, ""))}
    page = with_reference(page, values.get("ref"))
    grids = grids_of(page, values)
    chosen_presets = presets_of(page, values)
    chosen = chosen_of(page, grids, checked)
    selected = ()
    if page.map is not None and len(chosen[page.map.axis]) < len(
        page.values(page.map.axis, grids)
    ):
        selected = tuple(chosen[page.map.axis])
    is_distribution = page.kind == "distribution"
    zone = values.get("zone")
    # a range over the whole drawn axis is no range: the outer merge applies everywhere
    if zone is not None and tuple(zone) == tuple(
        spec.distribution_of(page).display_range or ()
    ):
        zone = None
    by = (*page.always_by, *values.get("by", page.by))
    sa = bool(values.get("sa", page.sa and page.seasonal_adjustment is not None))
    settings = {**keys.page_values(values), "by": by, "sa": sa}
    cards = (
        tuple(
            cascade(page, card, settings, steps)
            for card in cards_of(page, values, steps, most)
        )
        if is_distribution
        else ()
    )
    state = ViewState(
        page=page,
        h=prepare(chosen_presets, tuple(sorted(grids.items()))),
        on_grids=lambda other: prepare(chosen_presets, tuple(sorted(other.items()))),
        chosen=chosen,
        grids=grids,
        by=by,
        cards=cards,
        period=values.get("period") or "",
        sa=sa,
        min_count=values.get(
            "min_count", spec.distribution_of(page).min_count if is_distribution else 0
        )
        or 0,
        selected=selected,
        steps=steps,
        merge=merge_of(values.get("k"), values.get("k_inside"), zone),
        options=dict(options or {}),
        memo=memo if memo is not None else {},
        shown=int(values.get("show") or 0),
        ident=(
            chosen_presets,
            tuple(sorted(grids.items())),
            tuple((a, tuple(v)) for a, v in chosen.items()),
        ),
    )
    return state


def with_reference(page: Page, label: Any) -> Page:
    """Return the page with the reference period chosen (a label of ``TimeAxis.refs``); unchanged for another label, or without a time axis."""
    time = page.time
    if (
        time is None
        or label is None
        or label == time.ref_label
        or label not in time.refs
    ):
        return page
    chosen = replace(
        page, time=replace(time, ref=time.refs[label], ref_label=str(label))
    )
    chosen.__dict__["_statistics"] = (
        page.statistics()
    )  # the same statistics: keep them resolved
    return chosen


def merge_of(
    outside: int | None, inside: int | None, zone: list[float] | None
) -> Merge:
    """Return the bins to merge: ``inside`` the ``zone`` (two ends) and ``outside`` it; without a zone, ``outside`` everywhere."""
    lower, upper = (zone or [None, None])[:2]
    return Merge(
        inside=max(int(inside or 1), 1),
        outside=max(int(outside or 1), 1),
        lower=lower,
        upper=upper,
    )


def spread_handles(n: int | None) -> list[float]:
    """Return ``n`` handles spread evenly between 10% and 90% (one: the median)."""
    n = max(1, min(int(n or 1), 9))
    if n == 1:
        return [0.5]
    return [round(0.1 + 0.8 * i / (n - 1), 2) for i in range(n)]


def everything(page: Page) -> dict[str, list[str]]:
    """Return every checklist's values all checked, by checklist key."""
    return {
        slot_key(axis, grid): [encode(v) for v in page.values(axis, {axis: grid})]
        for axis, grid in slots(page)
    }


def selection_after(
    page: Page,
    trigger: Mapping | None,
    clicked: bool,
    checked: list[list[str] | None],
    click: dict | None = None,
) -> list[list[str] | None]:
    """Return every checklist's values after an action, in the order of ``slots(page)``.

    ``trigger``: the id of what was used (``{"role", "key"}``; None on loading);
    ``clicked``: whether it was a click (not a button being drawn); ``click``: the map's
    click data. Loading and "Clear all" check everything; a checklist's "All" / "None"
    and a chip's ✕ (all again) act on that checklist; a click on the map selects a region.
    """
    keys = [slot_key(a, g) for a, g in slots(page)]
    all_values = everything(page)
    selected = dict(zip(keys, checked, strict=True))
    if trigger is None or trigger["role"] == "clear":
        selected = all_values
    elif trigger["role"] == "graph":
        key = slot_key(spec.map_of(page).axis, None)
        selected[key] = clicked_region(selected[key] or [], all_values[key], click)
    elif clicked:
        selected[trigger["key"]] = (
            [] if trigger["role"] == "none" else all_values[trigger["key"]]
        )
    return [selected[k] for k in keys]


def clicked_region(
    checked: list[str], everything: list[str], click: dict | None
) -> list[str]:
    """Return the map facet's checked values after a click on a region.

    With every region checked, the click selects that region only; otherwise it adds
    or removes it; removing the last one checks every region again.
    """
    point = (click or {}).get("points", [{}])[0]
    region = point.get("customdata", point.get("location"))
    if isinstance(region, list):
        region = region[0]
    if region is None:
        return checked
    value = encode(region)
    if set(checked or []) == set(everything):
        return [value]
    toggled = (
        [v for v in checked if v != value] if value in checked else [*checked, value]
    )
    return toggled or everything
