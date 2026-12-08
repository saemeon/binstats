"""The controls of a page, as data (``spec.Control``): groups of them, the views' own, and their values.

Each control group (``GROUPS``) is a function of the page's ``Setting`` that returns
its controls; ``collect`` lists a page's controls; ``coerce`` turns the raw values the
browser sends into the values the state uses (defaults, numbers clamped to their
range, types); ``visible`` says which controls are shown. No Dash: the kinds are drawn
by ``layout.COMPONENTS``.
"""

import base64
import json
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

from . import comparers as comparers_
from . import keys, levels
from .spec import (
    Card,
    Comparer,
    Control,
    Distribution,
    Page,
    Step,
    distribution_of,
    grids_of,
    labels_of,
)

#: The most bins the merge controls join into one.
MAX_MERGE = 10
#: Slots whose single view needs no menu.
UNLISTED = ("weights", "data")


def has_zone(page: Page) -> bool:
    """Return whether a page offers a range of the axis with its own merging (a distribution with a display range)."""
    return (
        isinstance(page.content, Distribution)
        and page.content.display_range is not None
    )


@dataclass(frozen=True)
class Setting:
    """What a control group sees: the page, its periods (latest first), the views it offers per slot (key -> label), the registered views per slot, the steps it offers (in order) and the number of cards."""

    page: Page
    periods: list[str]
    offered: Mapping[str, Mapping[str, str]]
    views: Mapping[str, Mapping[str, Any]]
    steps: Mapping[str, Step] = field(default_factory=dict)
    cards: int = 4
    comparers: Mapping[str, Comparer] = field(
        default_factory=lambda: dict(comparers_.COMPARERS)
    )


def conditions(when: tuple | None) -> tuple[tuple[str, tuple], ...]:
    """Return a control's ``when`` as a tuple of conditions (one condition, or none, too)."""
    if when is None:
        return ()
    return (when,) if isinstance(when[0], str | frozenset) else tuple(when)


def _spanned(control: Control, page: Page) -> Control | None:
    """Return a range control without bounds spanning the page's display range (None: the page has none, the control is left out)."""
    if control.kind != "range" or control.min is not None:
        return control
    display_range = distribution_of(page).display_range
    if display_range is None:
        return None
    lower, upper = display_range
    return replace(
        control,
        min=lower,
        max=upper,
        step=control.step or (upper - lower) / 200,
        default=control.default or (lower, upper),
    )


def _owned(
    own: Control,
    key: str,
    label: str,
    chosen: tuple[str, tuple],
    rename: Callable[[str], str],
    section: str,
    page: Page,
    siblings: frozenset[str] = frozenset(),
) -> Control | None:
    """Return a statistic's or step's own control in a card: its key, its label, shown while it is chosen and its own conditions hold.

    A condition on one of its owner's controls (``siblings``) is renamed with it; one on
    a page's control (e.g. a grid) keeps its key.
    """
    spanned = _spanned(own, page)
    if spanned is None:
        return None
    own = spanned
    when = (
        chosen,
        *(
            (rename(k) if k in siblings else k, allowed)
            for k, allowed in conditions(own.when)
        ),
    )
    return replace(own, key=key, label=label, when=when, section=section)


def cards(setting: Setting) -> list[Control]:
    """Return the controls of every card (a distribution page), each in its own section ``card:<i>``.

    A card: whether it is shown (card 0 always is), its statistics (several to
    compare) and each one's parameters, its weight (where the page offers several), its
    own grouping (or the page's), its steps before and after the statistic and each
    one's parameters, and a comparison (``comparison``). A card starts as the page's
    card of its number (``Distribution.cards``); card 0 otherwise with the page's
    statistic, the others off. With several cards, which one the views of one value show.
    """
    page, content = setting.page, setting.page.content
    if not isinstance(content, Distribution):
        return []
    statistics = page.statistics()
    stages = {
        stage: {
            k: step.label for k, step in setting.steps.items() if step.stage == stage
        }
        for stage in ("pre", "post")
    }
    found = []
    for i in range(setting.cards):
        section = keys.section(i)
        start = content.cards[i] if i < len(content.cards) else None
        base = start or Card(stats=(content.stat,))
        card_key = keys.card
        if i > 0:
            found.append(
                Control(
                    card_key(i, "on"),
                    "Show this series",
                    "switch",
                    start is not None,
                    section=section,
                )
            )
        found.append(
            Control(
                card_key(i, "stat"),
                f"Statistics of {content.axis_label}",
                "multiselect",
                base.stats,
                {k: s.label for k, s in statistics.items()},
                section=section,
            )
        )
        for key, statistic_ in statistics.items():
            for own in statistic_.controls:
                own = replace(
                    own, default=base.params.get(key, {}).get(own.key, own.default)
                )
                control = _owned(
                    own,
                    keys.param(i, key, own.key),
                    f"{statistic_.label} · {own.label}",
                    (card_key(i, "stat"), (key,)),
                    lambda k, key=key, i=i: keys.param(i, key, k),
                    section,
                    page,
                    frozenset(c.key for c in statistic_.controls),
                )
                found += [control] if control else []
        if page.groupable:  # the card's own grouping, else the chart's or the page's
            own_by = card_key(i, levels.own("by"))
            found.append(
                Control(
                    own_by,
                    "Own: group by",
                    "switch",
                    base.by is not None,
                    section=section,
                )
            )
            groupable = {a: page.facets[a].title for a in page.groupable}
            found.append(
                Control(
                    card_key(i, "by"),
                    "Group by",
                    "checklist",
                    tuple(base.by or page.by),
                    groupable,
                    when=(own_by, (True,)),
                    section=section,
                )
            )
        if content.weights:
            weights = {page.weight: page.unit, **content.weights}
            found.append(
                Control(
                    card_key(i, "weight"),
                    "Weighted by",
                    "select",
                    base.weight or page.weight,
                    weights,
                    section=section,
                )
            )
        for stage, title in (
            ("pre", "Before the statistic"),
            ("post", "After the statistic"),
        ):
            if not stages[stage]:
                continue
            found.append(
                Control(
                    card_key(i, stage),
                    title,
                    "checklist",
                    getattr(base, stage),
                    stages[stage],
                    section=section,
                )
            )
            for key, step in setting.steps.items():
                if step.stage != stage:
                    continue
                for own in step.controls:
                    own = replace(
                        own,
                        default=base.step_params.get(key, {}).get(own.key, own.default),
                    )
                    control = _owned(
                        own,
                        keys.step(i, key, own.key),
                        f"{step.label} · {own.label}",
                        (card_key(i, stage), (key,)),
                        lambda k, key=key, i=i: keys.step(i, key, k),
                        section,
                        page,
                        frozenset(c.key for c in step.controls),
                    )
                    found += [control] if control else []
        found += comparison(setting, i, base)
    if setting.cards > 1:
        shown = {i: f"Series {i + 1}" for i in range(setting.cards)}
        others_on = (
            frozenset(keys.card(i, "on") for i in range(1, setting.cards)),
            (True,),
        )  # shown while a further series is on
        found.append(
            Control(
                "show", "Views of one value show", "select", 0, shown, when=others_on
            )
        )
    return found


def comparison(setting: Setting, i: int, base: Card) -> list[Control]:
    """Return card ``i``'s comparison: what it is set against (another card, a group, a period: ``comparers.options``), the facet and group of a group reference, and how (a comparer)."""
    page = setting.page
    section, card_key = keys.section(i), keys.card
    references = comparers_.options(page, setting.cards, i)
    if not references or not setting.comparers:
        return []
    against = card_key(i, "against")
    start = comparers_.key_of(base.against)
    found = [
        Control(
            against,
            "Compare with",
            "select",
            start,
            {"": "Nothing", **references},
            section=section,
        )
    ]
    comparable = comparers_.comparable(page)
    if comparable:
        groups = ("pooled", "others", "level")
        # a page's card starts with its own reference's facet and group
        ref = base.against
        along = (
            ref.axis
            if ref is not None and ref.axis in comparable
            else next(iter(comparable))
        )
        found.append(
            Control(
                card_key(i, "along"),
                "… along",
                "select",
                along,
                comparable,
                when=(against, groups),
                section=section,
            )
        )
        for axis in comparable:
            labels = {
                str(v): label for v, label in labels_of(page.facets[axis]).items()
            }
            first = (
                str(ref.level)
                if ref is not None and ref.axis == axis and str(ref.level) in labels
                else next(iter(labels))
            )
            when = ((against, ("level",)), (card_key(i, "along"), (axis,)))
            found.append(
                Control(
                    keys.level(i, axis),
                    "… the group",
                    "select",
                    first,
                    labels,
                    when=when,
                    section=section,
                )
            )
    how = {k: c.label for k, c in setting.comparers.items()}
    first = base.compare or next(iter(how))
    found.append(
        Control(
            card_key(i, "compare"),
            "… as",
            "select",
            first,
            how,
            when=(against, tuple(references)),
            section=section,
        )
    )
    return found


def reference(setting: Setting) -> list[Control]:
    """Return the reference period of the comparisons over time (decompositions, distances, changes of the distribution), where the time axis offers several."""
    time = setting.page.time
    if time is None or len(time.refs) < 2:
        return []
    options = {label: label.capitalize() for label in time.refs}
    first = time.ref_label if time.ref_label in options else next(iter(options))
    return [Control("ref", "Reference period", "select", first, options)]


def compose(
    values: Mapping[str, Any],
    action: str,
    source: int | None,
    most: int,
    start: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the values to change for an action on the cards: ``"add"`` shows the first card that is off, at its first values (``start``); ``"duplicate"`` copies card ``source`` into it.

    A copy compared with the card it lands in is compared with nothing. Nothing
    changes when every card is on.
    """
    free = next((i for i in range(1, most) if not values.get(keys.card(i, "on"))), None)
    if free is None:
        return {}
    prefix = keys.card(free, "")
    changes = {key: value for key, value in start.items() if key.startswith(prefix)}
    if action == "duplicate" and source is not None:
        for key, value in keys.under(values, keys.card(source, "")).items():
            changes[prefix + key] = value
        if changes.get(keys.card(free, "against")) == f"card:{free}":
            changes[keys.card(free, "against")] = ""
    changes[keys.card(free, "on")] = True
    return changes


def grouping(setting: Setting) -> list[Control]:
    """Return the groupings, combinable."""
    page = setting.page
    label = (
        "Group by (combinable)"
        if page.kind == "distribution"
        else "Split the parts by (combinable)"
    )
    # a chart or a series may group otherwise (``levels``)
    return [
        Control(
            "by",
            label,
            "checklist",
            tuple(page.by),
            {a: page.facets[a].title for a in page.groupable},
        )
    ]


def adjustment(setting: Setting) -> list[Control]:
    """Return the seasonal adjustment's switch, where the page has a method."""
    page = setting.page
    return (
        [Control("sa", "Seasonally adjusted", "switch", page.sa)]
        if page.seasonal_adjustment is not None
        else []
    )


def menus(setting: Setting) -> list[Control]:
    """Return a menu of views per slot that offers more than one, each view's own controls under it (shown while it is chosen)."""
    page, found = setting.page, []
    for slot, labels in setting.offered.items():
        if not labels:
            continue
        listed = slot not in UNLISTED and len(labels) > 1
        if listed:
            first = (
                page.views.get(slot)
                if page.views.get(slot) in labels
                else next(iter(labels))
            )
            found.append(
                Control(
                    keys.view(slot),
                    slot.capitalize(),
                    "select",
                    first,
                    dict(labels),
                    section=keys.plot_section(slot),
                )
            )
        for key in labels:
            for own in getattr(setting.views.get(slot, {}).get(key), "controls", ()):
                # shown while its view is chosen and its own conditions (on the view's other controls) hold
                renamed = tuple(
                    (keys.option(slot, key, k), allowed)
                    for k, allowed in conditions(own.when)
                )
                when = (((keys.view(slot), (key,)),) if listed else ()) + renamed
                found.append(
                    replace(
                        own,
                        key=keys.option(slot, key, own.key),
                        when=when or None,
                        section=keys.plot_section(slot),
                    )
                )
    return found


def grids(setting: Setting) -> list[Control]:
    """Return a choice of grid per interval facet with more than one."""
    page = setting.page
    found = [
        Control(
            keys.grid(axis),
            f"{page.facets[axis].title}: grid",
            "select",
            next(iter(grids_of(page.facets[axis]))),
            {g: g for g in grids_of(page.facets[axis])},
        )
        for axis in page.choosable_grids()
    ]
    return found


def period(setting: Setting) -> list[Control]:
    """Return the period of the views of one period (none without a time axis)."""
    page, periods = setting.page, setting.periods
    if not periods:
        return []
    label = page.time.label if page.time is not None else "Period"
    return [Control("period", label, "select", periods[0], {p: p for p in periods})]


def bins(setting: Setting) -> list[Control]:
    """Return the merging of neighbouring display bins, and differently within a range of the axis (a distribution page)."""
    page, content = setting.page, setting.page.content
    if not isinstance(content, Distribution):
        return []
    steps: dict[float, str] = {1: "1", 5: "5", MAX_MERGE: str(MAX_MERGE)}
    # placed with the distribution chart, which they concern most (the heatmap over time reads them too)
    where = (
        keys.plot_section("distribution")
        if setting.offered.get("distribution")
        else "page"
    )
    found = [
        Control(
            "k",
            "Merge neighbouring bins",
            "slider",
            1,
            min=1,
            max=MAX_MERGE,
            step=1,
            marks=steps,
            section=where,
        )
    ]
    if has_zone(page):
        # a finer (or coarser) resolution within a range of the axis: merge differently there
        # ``has_zone``: the page has a display range
        lower, upper = cast("tuple[float, float]", content.display_range)
        found.append(
            Control(
                "zone",
                "Within this range of the axis …",
                "range",
                (lower, upper),
                min=lower,
                max=upper,
                section=where,
            )
        )
        found.append(
            Control(
                "k_inside",
                "… merge this many instead",
                "slider",
                1,
                min=1,
                max=MAX_MERGE,
                step=1,
                marks=steps,
                section=where,
            )
        )
    return found


def minimum(setting: Setting) -> list[Control]:
    """Return the smallest weight per point drawn (a distribution page)."""
    page, content = setting.page, setting.page.content
    if not isinstance(content, Distribution):
        return []
    return [
        Control(
            "min_count",
            f"Smallest weight per point ({page.unit})",
            "number",
            content.min_count,
            min=0,
        )
    ]


def presets(setting: Setting) -> list[Control]:
    """Return one choice per preset, in the filters."""
    page = setting.page
    return [
        Control(
            keys.preset(key),
            p.title,
            "radio",
            p.default,
            {o: o for o in p.options},
            section="filters",
        )
        for key, p in page.presets.items()
    ]


#: The control groups, in sidebar order: each a function of the ``Setting`` that returns
#: its controls. ``app.build(controls=...)`` adds groups, replaces them, or drops them
#: (``None``); a dropped control's value is its default (the state's fallback).
GROUPS: Mapping[str, Callable[[Setting], list[Control]]] = {
    "cards": cards,
    "grouping": grouping,
    "adjustment": adjustment,
    "views": menus,
    "grids": grids,
    "period": period,
    "reference": reference,
    "bins": bins,
    "minimum": minimum,
    "presets": presets,
}


#: The page's settings a chart may set itself ("Own: …"), per slot: those its views use (a map is grouped by its regions).
CHART_OWN: Mapping[str, tuple[str, ...]] = {
    "chart": ("by", "sa", "period", "ref", "min_count"),
    "distribution": ("by", "period", "min_count"),
    "map": ("sa", "period", "ref", "min_count"),
}


def chart_own(controls: Sequence[Control], setting: Setting) -> list[Control]:
    """Return each chart's own settings (``CHART_OWN``): a switch "Own: …" and a copy of the page's control, in force while the switch is on (``levels.overrides``)."""
    page_wide = {c.key: c for c in controls if c.section == "page"}
    found = []
    for slot, labels in setting.offered.items():
        if not labels:
            continue
        for key in CHART_OWN.get(slot, ()):
            if key not in page_wide:
                continue
            control, switch = page_wide[key], keys.plot(slot, levels.own(key))
            label = control.label.removesuffix(" (combinable)").lower()
            found.append(
                Control(
                    switch,
                    f"Own: {label}",
                    "switch",
                    False,
                    section=keys.plot_section(slot),
                )
            )
            found.append(
                replace(
                    control,
                    key=keys.plot(slot, key),
                    section=keys.plot_section(slot),
                    when=(switch, (True,)),
                )
            )
    return found


def collect(
    setting: Setting, groups: Mapping[str, Callable[[Setting], list[Control]]]
) -> list[Control]:
    """Return every control of a page from its groups, in their order, then each chart's own settings (``chart_own``); raises on a key used twice."""
    found = [control for group in groups.values() for control in group(setting)]
    found += chart_own(found, setting)
    keys_ = [c.key for c in found]
    if twice := sorted({k for k in keys_ if keys_.count(k) > 1}):
        raise ValueError(f"{setting.page.name}: control keys used twice: {twice}")
    return found


def plain(value: object) -> Any:
    """Return a value as the store and the address hold it: JSON's types (a tuple as a list)."""
    return json.loads(json.dumps(value))


def defaults(controls: Sequence[Control]) -> dict[str, Any]:
    """Return every control's value at first (``default``), as the store holds it: a page's values before anything is set."""
    return {control.key: plain(default(control)) for control in controls}


def to_component(control: Control, value: Any) -> object:
    """Return a value as its control's component holds it: a switch ``[True]`` or ``[]``, several values a list."""
    if control.kind == "switch":
        return [True] if value else []
    if control.kind in ("checklist", "multiselect", "range"):
        return list(value or [])
    return value


def changed(stored: Mapping[str, Any], present: Mapping[str, Any]) -> list[str]:
    """Return the keys whose value in ``present`` (coerced, from the components shown) differs from the stored one."""
    return [
        key for key, value in present.items() if plain(stored.get(key)) != plain(value)
    ]


def inherited(key: str, values: Mapping[str, Any]) -> tuple[str, object] | None:
    """Return, for a switch "Own: …" (``levels.own``), the key of its copy and the page's value it starts from; None for another key."""
    head, found, name = key.rpartition(":own:")
    if not found or name not in values:
        return None
    return f"{head}:{name}", values[name]


def encode(
    page: str,
    values: Mapping[str, Any],
    controls: Sequence[Control],
    facets: Mapping[str, list] | None = None,
) -> str:
    """Return the values that differ from the defaults, and the facets' choice where not everything is checked, as a URL query (``?s=``: JSON, base64), tagged with the page; empty if there is nothing."""
    start = defaults(controls)
    differing = {
        key: plain(value)
        for key, value in values.items()
        if key in start and plain(value) != start[key]
    }
    if not differing and not facets:
        return ""
    found = {
        "page": page,
        "values": differing,
        **({"facets": dict(facets)} if facets else {}),
    }
    text = json.dumps(found, sort_keys=True, separators=(",", ":"))
    return "?s=" + base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")


def decode(
    page: str, search: str | None, controls: Sequence[Control]
) -> tuple[dict[str, Any], dict[str, list]]:
    """Return the values of a URL query made by ``encode`` for this page, coerced (an address of another version: values of the wrong kind take their defaults), and the facets' choice; nothing for another page or a query it cannot read."""
    token = urllib.parse.parse_qs((search or "").lstrip("?")).get("s", [""])[0]
    if not token:
        return {}, {}
    try:
        found = json.loads(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)))
    except (ValueError, TypeError):
        return {}, {}
    if not isinstance(found, dict) or found.get("page") != page:
        return {}, {}
    given = found.get("values", {}) if isinstance(found.get("values"), dict) else {}
    known = [c for c in controls if c.key in given]
    coerced, _ = coerce(known, given)
    facets = found.get("facets", {}) if isinstance(found.get("facets"), dict) else {}
    return {key: plain(value) for key, value in coerced.items()}, {
        k: list(v) for k, v in facets.items() if isinstance(v, list)
    }


def default(control: Control) -> Any:
    """Return a control's value at first."""
    if control.default is not None:
        return control.default
    if control.options:
        return (
            []
            if control.kind in ("checklist", "multiselect")
            else next(iter(control.options))
        )
    return (
        control.min
        if control.min is not None
        else (False if control.kind == "switch" else None)
    )


def _number(control: Control, value: Any) -> tuple[float | int, str | None]:
    """Return a number within the control's range, as an int if its step is whole, and a note if it had to change."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default(control), f"{control.label}: {value!r} is not a number"
    note = None
    if control.min is not None and number < control.min:
        number, note = control.min, f"{control.label}: at least {control.min:g}"
    if control.max is not None and number > control.max:
        number, note = control.max, f"{control.label}: at most {control.max:g}"
    whole = control.step is not None and float(control.step).is_integer()
    return (int(round(number)) if whole else number), note  # noqa: RUF046 - number may be a numpy float


def coerce_one(control: Control, value: object) -> tuple[object, str | None]:
    """Return one control's value from what a component or the store holds (missing: the default), and a note if it had to change.

    Numbers are clamped to their range; a choice not among the options falls back to the
    default; a range is two sorted numbers; a switch is True or False.
    """
    # an empty choice that is an option (e.g. "Nothing") is a choice, not a missing value
    if value == "" and control.options is not None and "" in control.options:
        return "", None
    if value is None or value == "":
        return default(control), None
    note = None
    if control.kind in ("slider", "number"):
        value, note = _number(control, value)
    elif control.kind == "range":
        numbers = (
            [_number(control, v)[0] for v in value]
            if isinstance(value, list | tuple)
            else []
        )
        if len(numbers) < 2:
            return default(control), f"{control.label}: {value!r} is not a range"
        value = tuple(sorted(numbers))
    elif control.kind == "switch":
        value = bool(value) and value != [] and value is not False
    elif control.kind in ("checklist", "multiselect"):
        known = set(control.options or {})
        value = tuple(
            v
            for v in (value if isinstance(value, list | tuple) else [value])
            if v in known
        )
        # a multiselect left empty takes its default: something is always chosen
        if control.kind == "multiselect" and not value:
            value = tuple(default(control) or ())
    elif control.options is not None and value not in control.options:
        note, value = f"{control.label}: {value!r} is not an option", default(control)
    return value, note


def coerce(
    controls: list[Control], raw: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Return every control's value (``coerce_one``; missing: the default), and the notes on values that had to change."""
    values, notes = {}, []
    for control in controls:
        values[control.key], note = coerce_one(control, raw.get(control.key))
        notes += [note] if note else []
    return values, notes


def visible(controls: list[Control], values: Mapping[str, Any]) -> dict[str, bool]:
    """Return whether each control is shown, given every control's value (its ``when``)."""
    shown = {}
    for control in controls:
        if control.when is None:
            shown[control.key] = True
        else:
            shown[control.key] = all(
                _met(values, other, allowed)
                for other, allowed in conditions(control.when)
            )
    return shown


def _met(
    values: Mapping[str, Any], other: str | frozenset[str], allowed: tuple
) -> bool:
    """Return whether a condition holds: the control ``other`` (or one of a set of them) has an allowed value."""
    if isinstance(other, frozenset):
        return any(_holds(values.get(key), allowed) for key in other)
    return _holds(values.get(other), allowed)


def _holds(value: object, allowed: tuple) -> bool:
    """Return whether a control's value meets a condition: is one of ``allowed``, or (several values) has one among them."""
    if isinstance(value, list | tuple):
        return bool(set(value) & set(allowed))
    return value in allowed
