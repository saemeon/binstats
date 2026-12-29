"""The page description: what a page shows, as frozen dataclasses, and its checks.

A ``Page`` names its histogram (``load``), its time axis and weight, the filters
(``facets``), groupings, presets, and one kind of content: a ``Distribution``
(statistics of one interval axis) or ``Contributions`` (the parts of a total's change,
from a function of the histogram). Optional: a ``MapSpec`` (regions on a
``Geography``), ``Flows`` (from one category axis to another), a seasonal adjustment.
``validate(page)`` checks a page on its own, ``check(page, h)`` against its loaded
histogram; both report every problem at once.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import pandas as pd
import polars as pl

from . import _core as binstats

#: Points (a group in a period) with a smaller weight are not drawn, unless a page says otherwise.
MIN_COUNT = 100
#: A number format (Plotly / d3) for fractions shown as percent.
PERCENT = ".1%"


@dataclass(frozen=True)
class Grid:
    """Bins of an interval axis: their ``edges`` and a label per bin, keyed by its lower edge."""

    edges: tuple[float, ...]
    labels: Mapping[float, str]

    def __post_init__(self) -> None:
        """Hold whole-number edges as floats: a rebinned histogram's edges are floats, and Polars matches one type only."""
        object.__setattr__(self, "edges", tuple(float(e) for e in self.edges))
        labels = {float(lo): label for lo, label in self.labels.items()}
        object.__setattr__(self, "labels", labels)


@dataclass(frozen=True)
class Facet:
    """A filter on one axis, also offered as a grouping.

    A category axis has ``labels`` (value -> label); an interval axis has ``grids``
    (name -> ``Grid``, the first by default; with several, the page offers a choice).
    ``closed``: its sidebar section starts folded (for long lists).
    """

    title: str
    labels: Mapping[object, str] | None = None
    grids: Mapping[str, Grid] | None = None
    closed: bool = False

    @property
    def is_interval(self) -> bool:
        """Whether the facet is an interval axis (offered on grids)."""
        return self.grids is not None


@dataclass(frozen=True)
class Preset:
    """A choice of selections applied to the histogram before the facets.

    ``options``: label -> a function of the histogram (Polars, eager or lazy; a pandas
    result is converted), or None for no selection. ``default``: the label chosen first.
    """

    title: str
    options: Mapping[str, Callable | None]
    default: str


@dataclass(frozen=True)
class Control:
    """A control of the view, as data: what it sets and how it is shown.

    - ``key``: the value's name (a view reads its own controls by key,
      ``ViewState.options``); ``label``: its text in the sidebar;
    - ``kind``: ``"select"`` (a dropdown of ``options``), ``"multiselect"`` (a dropdown
      of several, in the order chosen), ``"radio"``, ``"checklist"``
      (several of ``options``), ``"switch"`` (on or off), ``"slider"`` (one number in
      ``[min, max]`` by ``step``), ``"range"`` (several numbers on one bar: the default's
      length is the number of handles), ``"number"`` (a number typed, within
      ``[min, max]`` if given);
    - ``default``: the value at first (None: the first option, or ``min``);
    - ``options``: value -> label; ``min``, ``max``, ``step``, ``marks``: the bar's range,
      step and labelled points (value -> label);
    - ``when``: shown only while the control ``when[0]`` has one of the values ``when[1]``
      (of a control with several values: while one of them is among ``when[1]``;
      ``when[0]`` a frozenset of keys: while one of those controls has); or a tuple of
      such conditions, shown while all of them hold;
    - ``section``: where the arrangement puts it: ``"page"``, ``"filters"`` (presets),
      ``"plot:<slot>"`` (a chart's own) or ``"card:<i>"`` (the controls of card ``i``);
    """

    key: str
    label: str
    kind: str
    default: object = None
    options: Mapping[Any, str] | None = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    marks: Mapping[float, str] | None = None
    when: (
        tuple[str | frozenset[str], tuple]
        | tuple[tuple[str | frozenset[str], tuple], ...]
        | None
    ) = None
    section: str = "page"


@dataclass(frozen=True)
class Context:
    """What a statistic or a step is computed with: the distribution's axis, the weight, binstats' options, the facets' choice, its parameters.

    - ``tail`` and ``spread`` are passed to every binstats statistic that takes them;
    - ``chosen``: each facet's selected values (for statistics that look beyond the
      histogram, e.g. a population of their own);
    - ``params``: the values of the statistic's or step's own controls, by key;
    - ``single``: one value per group is wanted (a statistic with several parts, e.g.
      several quantiles, gives its middle one);
    - a step's: ``page``; ``keys``, the axes the card's statistics are computed by (the
      time axis, the grouping; a post-step's table has their columns, and ``part``);
      ``stat_params``, the card's statistics' parameters (statistic -> values).
    """

    axis: str
    weight: str
    tail: str | None
    spread: str
    chosen: Mapping[str, list]
    params: Mapping[str, object] = field(default_factory=dict)
    single: bool = True
    page: "Page | None" = None
    keys: tuple[str, ...] = ()
    stat_params: Mapping[str, Mapping[str, object]] = field(default_factory=dict)

    def param(self, key: str, default: object = None) -> Any:
        """Return one of its own controls' values (``default`` if it has none)."""
        value = self.params.get(key)
        return default if value is None else value


@dataclass(frozen=True)
class Statistic:
    """A statistic per group: ``func(h, by, context) -> table`` with the columns of ``by`` and ``value``.

    - ``format``: its number format, None for the distribution axis's own;
    - ``of_axis``: its title names the axis ("Median of …");
    - ``needs``: the measures it reads besides the weight (checked against the histogram);
    - ``decompose``: its change along an axis split into the groups' composition and
      their own change, ``decompose(h, context, *, group, along, ref, shapley) -> table``
      with the axis, the group's columns, ``composition`` and ``structure``; None if it
      has none;
    - ``controls``: its parameters as controls, shown while it is chosen; ``func``
      reads them with ``context.param(key, default)``;
    - ``name``: its label given its parameters, ``name(context) -> str`` (None: ``label``);
    - ``location``: its value is a point on the axis (a quantile, a centre), marked on
      the distribution;
    - ``region``: the range of the axis it is built on (the core, the untrimmed part,
      the band), ``region(h, by, context) -> table`` with the columns of ``by``,
      ``lower`` and ``upper``, shaded on the distribution; None if it has none;
    - ``weighted``: it weighs by ``context.weight``, so a card's weight applies; False
      for one built on stored sums (a mean from ``sum_<x>``, a ratio of sums), which a
      card's weight leaves as it is;
    - ``split``: a statistic that is a sum over groups splits its value into each
      group's part, exactly, ``split(h, by, group, context) -> table`` with the columns
      of ``by``, the group's and ``contribution`` (the parts add up to the value); None
      if it has none (its change may still decompose, ``decompose``).

    ``func`` may return a column ``part`` (a string) for a statistic with several values
    per group, each its own series (e.g. several quantiles); with ``context.single`` it
    returns one.

    The constructors in ``statistics`` build the common ones on binstats.
    """

    label: str
    func: Callable[[pl.DataFrame, list[str], Context], pl.DataFrame]
    format: str | None = None
    of_axis: bool = False
    needs: frozenset[str] = frozenset()
    decompose: Callable | None = None
    controls: tuple[Control, ...] = ()
    name: Callable[[Context], str] | None = None
    location: bool = False
    region: Callable[[pl.DataFrame, list[str], Context], pl.DataFrame] | None = None
    weighted: bool = True
    split: Callable[[pl.DataFrame, list[str], str, Context], pl.DataFrame] | None = None

    def title(self, context: Context) -> str:
        """Return its label given its parameters."""
        return self.name(context) if self.name is not None else self.label


@dataclass(frozen=True)
class Step:
    """A transformation before or after a statistic, composed in a card.

    - ``stage``: ``"pre"`` (``apply(h, context) -> h``: the histogram the statistics are
      computed on) or ``"post"`` (``apply(table, context) -> table``: the statistic's
      table, with the time axis, the groups' columns, ``value`` and maybe ``part``; a
      post-step may add a boolean ``raw``, true where it could not be applied);
    - ``controls``: its parameters, shown while it is chosen (``context.param``);
    - ``name``: its name in a series' name given its context (None: ``label`` in
      lower case);
    - ``history``: a pre-step that needs every period (e.g. a composition held at the
      first), so a view of one period applies it before taking the period;
    - ``unit``: a post-step that changes the unit: its key and number format (e.g.
      ``("growth", ".1%")``), or ``unit(context, before) -> (key, format)`` from the
      unit before it (a change keeps the format, in a unit of its own).

    The steps a page offers come from ``steps.GROUPS``, in their order.
    """

    label: str
    stage: str
    apply: Callable
    controls: tuple[Control, ...] = ()
    name: Callable[[Context], str] | None = None
    unit: (
        tuple[str, str] | Callable[[Context, tuple[str, str]], tuple[str, str]] | None
    ) = None
    history: bool = False

    def title(self, context: Context) -> str:
        """Return its name given its parameters."""
        return (
            self.name(context)
            if self.name is not None
            else self.label[:1].lower() + self.label[1:]
        )

    def unit_after(self, context: Context, before: tuple[str, str]) -> tuple[str, str]:
        """Return the unit (key, number format) after the step, given the unit before it."""
        unit = self.unit
        if unit is None:
            return before
        return unit if isinstance(unit, tuple) else unit(context, before)


@dataclass(frozen=True)
class Reference:
    """What a series is compared with (``Comparer``): another card, a group along a facet, or a period.

    ``kind``: ``"card"`` (card number ``card``: method against method), ``"pooled"``
    (all groups of ``axis`` together), ``"others"`` (the other groups of ``axis``),
    ``"level"`` (the group ``level`` of ``axis``), ``"earlier"`` (the period ``offset``
    earlier, named ``label``) or ``"base"`` (the first period with a value). A group
    reference is computed with the same statistic, steps and weight on the reference's
    histogram (``binstats.pair``); the series is grouped by ``axis``.
    """

    kind: str
    card: int | None = None
    axis: str | None = None
    level: object = None
    offset: pd.DateOffset | None = None
    label: str = ""


@dataclass(frozen=True)
class Comparer:
    """An operation on two series: the series ``a`` and its reference ``b`` (``Reference``), aligned on their keys.

    - ``func(a, b) -> expr``: Polars expressions of the two values (e.g. ``a - b``);
    - ``name(reference) -> str``: its name in a series' name, given the reference's name;
    - ``unit(before, reference) -> (key, format)``: the unit after it, from the unit
      before (a difference keeps the format in a unit of its own; a ratio is in percent).
    """

    label: str
    func: Callable[[pl.Expr, pl.Expr], pl.Expr]
    name: Callable[[str], str]
    unit: Callable[[tuple[str, str], "Reference"], tuple[str, str]]


@dataclass(frozen=True)
class Card:
    """A composed series: statistics with their parameters, a grouping, pre- and post-steps with theirs.

    - ``stats``: keys of the page's statistics; ``params``: statistic -> its controls'
      values;
    - ``by``: the grouping (None: the page's);
    - ``pre``, ``post``: keys of the page's steps (``steps.GROUPS``); ``step_params``:
      step -> its controls' values;
    - ``weight``: the measure its statistics weigh by (None: the page's;
      ``Distribution.weights`` offers them);
    - ``compare``, ``against``: a comparer (a key of ``comparers.COMPARERS``) and the
      reference it sets the series against (``Reference``), applied after the steps;
      None: no comparison;
    - ``number``: its number among the page's cards (a ``Reference`` to a card names it).
    """

    stats: tuple[str, ...]
    params: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    by: tuple[str, ...] | None = None
    pre: tuple[str, ...] = ()
    post: tuple[str, ...] = ()
    step_params: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    weight: str | None = None
    compare: str | None = None
    against: "Reference | None" = None
    number: int | None = None


@dataclass(frozen=True)
class Band:
    """A range of the distribution axis, ``[lower, upper)``: its share is a statistic, the bands together a stacked view."""

    label: str
    lower: float
    upper: float


@dataclass(frozen=True)
class Distribution:
    """A distribution page: statistics of one interval ``axis``.

    - ``axis_label``: the variable's name in titles; ``format``: its number format;
    - ``bins``: the distribution chart's bins, a coarsening of the stored grid (None: the
      stored grid); ``bin_width``: their width as printed (None: not printed);
      ``display_range``: the range drawn (None: every bin but the open ends);
    - ``statistics``: key -> ``Statistic``, added to the standard ones
      (``statistics.standard``, unless ``standard`` is False) or replacing those of the
      same key; ``bands``: key -> ``Band``, each also a statistic (its share);
    - ``stat``: the statistic shown first; ``cards``: the cards the page starts with
      (none: one card with ``stat``); ``min_count``: points with a smaller weight
      are not drawn; ``level``: an interval facet that is a level (e.g. the distance), for
      the statistic by its percentile;
    - ``tail``, ``spread``: binstats' treatment of the open outer bins and of the weight
      within a bin (``"edge"``: a quantile in an open bin is its finite edge);
    - ``weights``: measures a card may weigh its statistics by instead of the page's
      weight (measure -> label, e.g. the distance: a distance-weighted median); none: no choice;
    - ``share_edges``: the bins of the stacked and diverging shares over time (None:
      the edges of the ``bands``).
    """

    axis: str
    axis_label: str
    format: str = PERCENT
    bins: tuple[float, ...] | None = None
    bin_width: str | None = None
    display_range: tuple[float, float] | None = None
    statistics: Mapping[str, Statistic] = field(default_factory=dict)
    bands: Mapping[str, Band] = field(default_factory=dict)
    stat: str = "median"
    cards: tuple[Card, ...] = ()
    min_count: int = MIN_COUNT
    level: str | None = None
    tail: str | None = "edge"
    spread: str = "uniform"
    standard: bool = True
    weights: Mapping[str, str] = field(default_factory=dict)
    share_edges: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Measures:
    """The units and a total at both ends of a change (``t``, ``b``): sum measures, for the mean per unit and its decomposition.

    ``label``: the total's name per unit (e.g. "output").
    """

    units_t: str
    units_b: str
    total_t: str
    total_b: str
    label: str


@dataclass(frozen=True)
class Contributions:
    """A contributions page: the parts of a total's change.

    ``func(h, keys) -> table`` (Polars in; pandas or Polars out) with the time axis,
    the columns ``keys``, ``part`` and ``contribution`` (fractions of the total at the
    reference); ``parts``: the part keys in drawing order, with labels; ``title``: the
    total's name; ``measures``: for the decomposition of the mean per unit within and
    between groups; ``format``: the contributions' number format.
    """

    func: Callable
    parts: Mapping[str, str]
    title: str
    measures: Measures | None = None
    format: str = PERCENT


@dataclass(frozen=True)
class Geography:
    """Regions to draw a map on.

    ``shapes``: GeoJSON whose features' ids are the regions' keys; ``centres``: key ->
    (lon, lat); ``tiles``: key -> (column, row) of a grid of equal squares; ``total``:
    the name of all regions together (the reference line).
    """

    shapes: Mapping
    centres: Mapping[str, tuple[float, float]]
    tiles: Mapping[str, tuple[int, int]]
    total: str


@dataclass(frozen=True)
class MapSpec:
    """A map of a statistic by region: ``axis``, a category facet holding the regions' keys, on ``geography``."""

    axis: str
    geography: Geography


@dataclass(frozen=True)
class Flows:
    """Weights from one category facet to another (e.g. the region of home to that of work).

    ``origin``, ``destination``: two category facets with the same values. With a map
    on ``destination``, the flows are also drawn as arrows on it.
    """

    origin: str
    destination: str


@dataclass(frozen=True)
class TimeAxis:
    """The time axis of a page.

    ``name``: its column; ``label``: what one step is called in the controls (e.g.
    "Month"); ``format``: a period in titles (``strftime``); ``ref``: the comparison
    period, as an offset back (changes, decompositions, distances); ``ref_label``: its
    name in titles; ``refs``: the reference periods offered (label -> offset; the page's
    control, ``ref`` first), none: ``ref`` only.
    """

    name: str = "date"
    label: str = "Month"
    format: str = "%Y-%m"
    ref: pd.DateOffset = field(default_factory=lambda: pd.DateOffset(months=12))
    ref_label: str = "12 months earlier"
    refs: Mapping[str, pd.DateOffset] = field(
        default_factory=lambda: {
            "12 months earlier": pd.DateOffset(months=12),
            "3 months earlier": pd.DateOffset(months=3),
            "1 month earlier": pd.DateOffset(months=1),
        }
    )


@dataclass(frozen=True)
class Page:
    """A page: one histogram, its filters, and a distribution or contributions to show.

    - ``name``: the page's id (unique); ``path``: its URL; ``title``: its name in the
      navigation; ``about``: a line above the charts;
    - ``load``: returns the histogram (pandas, Polars eager or lazy); pages with the
      same ``load`` share one copy; ``unit``: what the weight counts (plural);
      ``weight``: the measure every statistic weighs by;
    - ``time``: the time axis, or None for a cross-section (one period);
    - ``facets``: axis -> ``Facet``; ``by``: the grouping shown first; ``always_by``:
      axes always grouped (never pooled); ``presets``: key -> ``Preset``; ``keep``: axes
      the content needs besides the facets (summed out otherwise);
    - ``seasonal_adjustment``: ``(frame, value, *, additive) -> frame`` with
      ``<value>_sa`` added, for one series in time order (pandas, the time column as
      named); raises ``ValueError`` if it cannot; ``additive``: adjusted parts add up
      to the adjusted total. Without it the page offers no adjustment. ``sa``:
      adjusted at first;
    - ``views``: slot -> the view shown first; ``map``: a ``MapSpec``; ``flows``: a ``Flows``.
    """

    name: str
    path: str
    title: str
    load: Callable
    unit: str
    facets: Mapping[str, Facet]
    content: Distribution | Contributions
    about: str = ""
    weight: str = "count"
    time: TimeAxis | None = field(default_factory=TimeAxis)
    by: tuple[str, ...] = ()
    always_by: tuple[str, ...] = ()
    presets: Mapping[str, Preset] = field(default_factory=dict)
    keep: tuple[str, ...] = ()
    seasonal_adjustment: Callable | None = None
    sa: bool = False
    views: Mapping[str, str] = field(default_factory=dict)
    map: MapSpec | None = None
    flows: Flows | None = None

    @property
    def kind(self) -> str:
        """Return ``"distribution"`` or ``"contributions"``."""
        return (
            "distribution"
            if isinstance(self.content, Distribution)
            else "contributions"
        )

    @property
    def time_name(self) -> str | None:
        """Return the time axis's column, None without one."""
        return self.time.name if self.time is not None else None

    @property
    def groupable(self) -> list[str]:
        """Return the facets offered as groupings (all but those always grouped)."""
        return [a for a in self.facets if a not in self.always_by]

    def default_grids(self) -> dict[str, str]:
        """Return the first grid of every interval facet."""
        return {
            a: next(iter(grids_of(f))) for a, f in self.facets.items() if f.is_interval
        }

    def choosable_grids(self) -> list[str]:
        """Return the interval facets with more than one grid (a choice in the view)."""
        return [
            a for a, f in self.facets.items() if f.is_interval and len(grids_of(f)) > 1
        ]

    def column(self, axis: str) -> str:
        """Return the column a facet selects on: the lower edge for an interval axis."""
        return f"{axis}_lo" if self.facets[axis].is_interval else axis

    def values(self, axis: str, grids: Mapping[str, str | None]) -> dict:
        """Return a facet's values and their labels (an interval axis: its grid's bins)."""
        facet = self.facets[axis]
        return (
            dict(
                grids_of(facet)[cast("str", grids[axis])].labels
            )  # an interval facet's grid is named
            if facet.is_interval
            else dict(labels_of(facet))
        )

    def statistics(self) -> dict[str, Statistic]:
        """Return every statistic a distribution page offers, by key, in menu order (none on a contributions page); resolved once per page."""
        found = self.__dict__.get(
            "_statistics"
        )  # a frozen dataclass: the cache bypasses __setattr__
        if found is None:
            from . import (
                statistics,
            )

            found = statistics.offered(self)
            self.__dict__["_statistics"] = found
        return found

    def period(self, value: str) -> str:
        """Return a period (``YYYY-MM-DD``) as titles print it; empty for a cross-section."""
        if self.time is None or not value:
            return ""
        return pd.Timestamp(value).strftime(self.time.format)


def grids_of(facet: Facet) -> Mapping[str, Grid]:
    """Return the grids of an interval facet."""
    return cast("Mapping[str, Grid]", facet.grids)  # an interval facet has grids


def labels_of(facet: Facet) -> Mapping[object, str]:
    """Return the labels of a category facet."""
    return cast("Mapping[object, str]", facet.labels)  # a category facet has labels


def time_of(page: Page) -> TimeAxis:
    """Return the time axis of a page that has one."""
    return cast("TimeAxis", page.time)  # called for pages over time only


def distribution_of(page: Page) -> Distribution:
    """Return the content of a distribution page."""
    return cast("Distribution", page.content)  # called for distribution pages only


def contributions_of(page: Page) -> Contributions:
    """Return the content of a contributions page."""
    return cast("Contributions", page.content)  # called for contributions pages only


def map_of(page: Page) -> MapSpec:
    """Return the map of a page that has one."""
    return cast("MapSpec", page.map)  # the map view is offered with a map only


def flows_of(page: Page) -> Flows:
    """Return the flows of a page that has them."""
    return cast("Flows", page.flows)  # the flows view is offered with flows only


def _sorted(values: Iterable) -> list:
    """Return values sorted where they can be (mixed types: as they are)."""
    try:
        return sorted(values)
    except TypeError:
        return list(values)


def validate(page: Page) -> list[str]:
    """Return the problems of a page on its own (empty if none)."""
    problems = []
    for axis, facet in page.facets.items():
        if (facet.labels is None) == (facet.grids is None):
            problems.append(
                f"facet {axis!r}: give labels or grids, not both or neither"
            )
    for axis in [*page.by, *page.always_by]:
        if axis not in page.facets:
            problems.append(f"grouping {axis!r} is not a facet")  # noqa: PERF401 - one check after the other reads better
    for key, preset in page.presets.items():
        if preset.default not in preset.options:
            problems.append(f"preset {key!r} has no option {preset.default!r}")
    if page.sa and page.seasonal_adjustment is None:
        problems.append("sa is set but there is no seasonal_adjustment")
    if page.time is None and page.seasonal_adjustment is not None:
        problems.append("a page without a time axis has no seasonal adjustment")
    categories = [
        a for a, f in page.facets.items() if not f.is_interval and f.labels is not None
    ]
    if page.map is not None:
        if page.map.axis not in categories:
            problems.append(f"map axis {page.map.axis!r} is not a category facet")
        else:
            geography = page.map.geography
            keys = set(labels_of(page.facets[page.map.axis]))
            shapes = {f.get("id") for f in geography.shapes.get("features", [])}
            for name, known in (
                ("centres", set(geography.centres)),
                ("tiles", set(geography.tiles)),
                ("shapes", shapes),
            ):
                if missing := _sorted(keys - known):
                    problems.append(f"map: regions without {name}: {missing[:5]}")
    if page.flows is not None:
        problems.extend(
            f"flows axis {axis!r} is not a category facet"
            for axis in (page.flows.origin, page.flows.destination)
            if axis not in categories
        )
    content = page.content
    if isinstance(content, Distribution):
        if content.stat not in page.statistics():
            problems.append(f"no statistic {content.stat!r}")
        if content.level is not None and (
            content.level not in page.facets
            or not page.facets[content.level].is_interval
        ):
            problems.append(f"the level {content.level!r} is not an interval facet")
        if content.bins is not None and any(
            a >= b for a, b in zip(content.bins, content.bins[1:], strict=False)
        ):
            problems.append("the distribution's bins are not increasing")
        for key, band in content.bands.items():
            if not band.lower < band.upper:
                problems.append(f"band {key!r}: lower is not below upper")
        if (
            content.display_range is not None
            and not content.display_range[0] < content.display_range[1]
        ):
            problems.append("the display range is empty")
    return [f"{page.name}: {p}" for p in problems]


def stored_edges(h: pl.DataFrame | pl.LazyFrame, axis: str) -> tuple[float, ...]:
    """Return the edges of an interval axis as stored: every lower and upper edge, sorted."""
    frame = h.lazy() if isinstance(h, pl.DataFrame) else h
    ends = frame.select(
        pl.concat([pl.col(f"{axis}_lo"), pl.col(f"{axis}_hi")]).unique().sort()
    ).collect()
    return tuple(ends.to_series().to_list())


def cut_edges(
    h: pl.DataFrame | pl.LazyFrame, axis: str, edges: tuple[float, ...], weight: str
) -> list[float]:
    """Return the ``edges`` that fall inside a filled bin of the histogram (``binstats.unresolved``): none if ``edges`` can rebin it.

    Empty bins are not stored, so a grid need not coarsen the stored edges, only never
    cut a bin that holds weight.
    """
    projected = binstats.project(h, axis)
    if isinstance(projected, pl.LazyFrame):
        projected = projected.collect()
    return list(binstats.unresolved(projected, axis, list(edges), weight=weight))


def check(page: Page, h: pl.DataFrame | pl.LazyFrame) -> list[str]:
    """Return the problems of a page against its loaded histogram (Polars, eager or lazy; empty if none).

    Checks that every axis and measure the page names exists, with the right kind; that
    every category value of the histogram has a label; that the facets' grids and the
    distribution's bins never cut a filled bin. Axes a preset adds or renames are not
    seen here.
    """
    schema = binstats.schema(h)
    axes, measures = schema.axes, set(schema.measures)
    frame = h.lazy() if isinstance(h, pl.DataFrame) else h
    problems = []
    if page.time is not None and (
        page.time.name not in axes or axes[page.time.name].kind != "time"
    ):
        problems.append(f"the histogram has no time axis {page.time.name!r}")
    if page.weight not in measures:
        problems.append(f"the histogram has no measure {page.weight!r} (the weight)")
    for axis, facet in page.facets.items():
        if axis not in axes:
            problems.append(f"facet {axis!r} is not an axis of the histogram")
        elif facet.is_interval != (axes[axis].kind == "interval"):
            problems.append(
                f"facet {axis!r}: the histogram's axis is {axes[axis].kind}"
            )
        elif facet.is_interval:
            for name, grid in grids_of(facet).items():
                if cut := cut_edges(frame, axis, grid.edges, page.weight):
                    problems.append(
                        f"facet {axis!r}: the grid {name!r} cuts filled bins at {cut[:5]}"
                    )
        else:
            found = set(
                frame.select(pl.col(axis).unique()).collect().to_series().to_list()
            )
            if missing := _sorted(map(str, found - set(labels_of(facet)) - {None})):
                problems.append(
                    f"facet {axis!r}: values without a label: {missing[:5]}"
                )
    content = page.content
    if isinstance(content, Distribution):
        if content.axis not in axes or axes[content.axis].kind != "interval":
            problems.append(
                f"the distribution axis {content.axis!r} is not an interval axis"
            )
        elif content.bins is not None and (
            cut := cut_edges(frame, content.axis, content.bins, page.weight)
        ):
            problems.append(f"the distribution's bins cut filled bins at {cut[:5]}")
        for key, statistic in page.statistics().items():
            problems += [
                f"statistic {key!r} needs the measure {m!r}"
                for m in sorted(statistic.needs - measures)
            ]
    elif content.measures is not None:
        m = content.measures
        problems += [
            f"no measure {n!r}"
            for n in (m.units_t, m.units_b, m.total_t, m.total_b)
            if n not in measures
        ]
    return [f"{page.name}: {p}" for p in problems]
