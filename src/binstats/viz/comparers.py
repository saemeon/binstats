"""Comparisons of two series (``spec.Comparer``): a series against its reference (``spec.Reference``).

The reference is another card's series (one method against another), a group along a
facet (all groups pooled, the other groups, one group: ``binstats.pair`` gives its
histogram, the same statistic and steps are computed on it) or a period (earlier, the
first). A comparer is an operation on the two aligned values (``COMPARERS``: a
difference, a ratio, a log ratio, an index); ``app.build(comparers=...)`` adds, replaces
Pure functions, no Dash; ``compute`` composes them into the cards' series.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import cast

import pandas as pd
import polars as pl

from . import _core as binstats
from .spec import Card, Comparer, Page, Reference, labels_of

# ---------------------------------------------------------------------------
# The comparers
# ---------------------------------------------------------------------------


def _difference_unit(before: tuple[str, str], reference: Reference) -> tuple[str, str]:
    """Return the unit of a difference: the format kept, in a unit of its own (a change over time, a gap otherwise)."""
    word = "change" if reference.kind in ("earlier", "base") else "difference"
    return (f"{before[0]} {word}", before[1])


#: The comparers every page offers.
COMPARERS: Mapping[str, Comparer] = {
    "difference": Comparer(
        "Difference (a − b)",  # noqa: RUF001 - typographic minus in the label
        lambda a, b: a - b,
        lambda ref: f"minus {ref}",
        _difference_unit,
    ),
    "ratio": Comparer(
        "Relative (a / b − 1)",  # noqa: RUF001 - typographic minus in the label
        lambda a, b: pl.when(b > 0).then(a / b - 1),
        lambda ref: f"relative to {ref}",
        lambda before, ref: ("relative", ".1%"),
    ),
    "log": Comparer(
        "Log ratio (ln a / b)",
        lambda a, b: pl.when((a > 0) & (b > 0)).then((a / b).log()),
        lambda ref: f"log ratio to {ref}",
        lambda before, ref: ("log ratio", ".3f"),
    ),
    "index": Comparer(
        "Index (b = 100)",
        lambda a, b: pl.when(b != 0).then(100 * a / b),
        lambda ref: f"index, {ref} = 100",
        lambda before, ref: ("index", ".1f"),
    ),
}


# ---------------------------------------------------------------------------
# References: what a page offers, their names, the grouping they need
# ---------------------------------------------------------------------------


def comparable(page: Page) -> dict[str, str]:
    """Return the facets a group reference may run along (category facets offered as groupings), by axis: their titles; the page's grouping first."""
    axes = [*page.by, *page.groupable]
    return {
        a: page.facets[a].title
        for a in dict.fromkeys(axes)
        if a in page.groupable and not page.facets[a].is_interval
    }


def options(page: Page, most: int, own: int) -> dict[str, str]:
    """Return the references card ``own`` may be compared with, by their key in its control: the other cards, the groups, the periods."""
    found = {f"card:{j}": f"Series {j + 1}" for j in range(most) if j != own}
    if comparable(page):
        found |= {
            "pooled": "All groups together",
            "others": "The other groups",
            "level": "One group",
        }
    if (
        page.time is not None
    ):  # the reference period: the chart's or the page's (``TimeAxis.refs``)
        found |= {"earlier": "The reference period", "base": "The first period"}
    return found


def reference(
    page: Page, key: str | None, along: str | None = None, level: object = None
) -> Reference | None:
    """Return the reference of a control's key (``options``), with the facet it runs along and the group it names; None: no comparison."""
    if not key:
        return None
    kind, _, rest = key.partition(":")
    if kind == "card":
        return Reference("card", card=int(rest))
    if kind in ("pooled", "others", "level"):
        axis = along or next(iter(comparable(page)), None)
        return Reference(kind, axis=axis, level=level) if axis is not None else None
    if (
        kind == "earlier" and page.time is not None
    ):  # the reference period in force (``state.with_reference``)
        return Reference("earlier", offset=page.time.ref, label=page.time.ref_label)
    if kind == "base":
        return Reference("base")
    return None


def key_of(ref: Reference | None) -> str:
    """Return a reference's key in a card's control (``options``); empty for none."""
    if ref is None:
        return ""
    return f"card:{ref.card}" if ref.kind == "card" else ref.kind


def reference_name(page: Page, ref: Reference) -> str:
    """Return a reference's name in a series' name."""
    if ref.kind == "card":
        number = cast("int", ref.card)  # a card reference names its card
        return f"series {number + 1}"
    if ref.kind in ("pooled", "others", "level"):
        facet = page.facets[cast("str", ref.axis)]  # a group reference has an axis
        title = facet.title.lower()
        if ref.kind == "level":
            return f"{title} {labels_of(facet).get(ref.level, ref.level)}"
        return (
            f"all groups of {title}"
            if ref.kind == "pooled"
            else f"the other groups of {title}"
        )
    if ref.kind == "earlier":
        return ref.label
    return "the first period"


def grouped(card: Card, by: Sequence[str] | None = None) -> Card:
    """Return a card grouped by ``by`` (None: its own grouping) and by the facet its group comparison runs along (each group is compared): a card's effective grouping, decided here only."""
    card = card if by is None else replace(card, by=tuple(by))
    ref = card.against if card.compare is not None else None
    if (
        ref is None
        or ref.kind not in ("pooled", "others", "level")
        or ref.axis in (card.by or ())
    ):
        return card
    return replace(card, by=(*(card.by or ()), ref.axis))


# ---------------------------------------------------------------------------
# The reference's values
# ---------------------------------------------------------------------------


def reference_histogram(h: pl.DataFrame, ref: Reference) -> pl.DataFrame:
    """Return the histogram of each group's reference along ``ref.axis`` (``binstats.pair``): every group's rows hold its reference's weight."""
    schema = binstats.schema(h)
    along = cast("str", ref.axis)  # a group reference has an axis
    axes = [a for a in schema.axes if a != along]
    names = list(schema.measures)
    target = {"pooled": "pooled", "others": "others"}.get(ref.kind, ref.level)
    # every cell of the reference, also those the group itself has none in
    paired = binstats.pair(
        h, along=along, ref=target, keys=axes, measures=names, how="outer"
    )
    columns = [c for a in axes for c in schema.axes[a].columns]
    found = paired.select(
        along, *columns, *[pl.col(f"{m}_ref").alias(m) for m in names]
    ).with_columns(
        # binstats may return a date as a datetime: back to the histogram's types
        *[pl.col(c).cast(h.schema[c]) for c in (along, *columns)]
    )
    # cells the reference does not have: no weight
    return found.filter(pl.any_horizontal(pl.col(names).fill_null(0) != 0))


def months(offset: pd.DateOffset) -> int | None:
    """Return an offset in whole months (None: it has days, hours, …)."""
    kwds = dict(offset.kwds)
    if not kwds or set(kwds) - {"months", "years"}:
        return None
    return int(kwds.get("months", 0)) + 12 * int(kwds.get("years", 0))


def lagged(
    table: pl.DataFrame, time: str, keys: list[str], offset: pd.DateOffset
) -> pl.DataFrame:
    """Return each series' value ``offset`` earlier as ``ref``, by ``keys`` and the time axis; an offset in months by month, whatever the day (month-end dates too)."""
    n = months(offset)
    if n is not None:
        month = pl.col(time).dt.year().cast(pl.Int64) * 12 + pl.col(
            time
        ).dt.month().cast(pl.Int64)
        own = table.select(*keys, time, _month=month)
        earlier = table.select(*keys, _month=month + n, ref=pl.col("value"))
        return own.join(
            earlier, on=[*keys, "_month"], how="inner", nulls_equal=True
        ).drop("_month")
    later = pd.to_datetime(table[time].to_pandas()) + offset
    shifted = table.select(*keys, ref=pl.col("value")).with_columns(
        pl.Series(time, later.dt.date).cast(table.schema[time])
    )
    return shifted


def based(table: pl.DataFrame, time: str, keys: list[str]) -> pl.DataFrame:
    """Return each series' value at the base period, the first at which any series has a value, as ``ref`` by ``keys``."""
    base = table.filter(pl.col("value").is_not_null())[time].min()
    return table.filter(pl.col(time) == base).select(*keys, ref=pl.col("value"))


def compared(
    table: pl.DataFrame, reference_: pl.DataFrame, comparer: Comparer
) -> pl.DataFrame:
    """Return the series with ``value`` set against the reference's ``ref`` (joined on their common keys; a missing reference: no value)."""
    on = [c for c in reference_.columns if c != "ref" and c in table.columns]
    joined = (
        table.join(reference_, on=on, how="left", nulls_equal=True)
        if on
        else table.join(reference_, how="cross")
    )
    return joined.with_columns(
        value=comparer.func(pl.col("value"), pl.col("ref"))
    ).drop("ref")
