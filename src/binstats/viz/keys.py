"""The keys of the controls, and what a change of one redraws: one place for the string protocol.

A control's value travels keyed by its key (``spec.Control.key``); the cards' controls
carry their card's number, a statistic's or step's own controls their owner's key. Every
key is built and read here, and what a change redraws follows from the key: a chart's
own settings redraw that chart only (``slot_of``); a grid or a preset changes the
histogram, so the facets' weights too (``changes_histogram``); anything else every chart.
"""

from collections.abc import Mapping
from typing import Any


def card(i: int, key: str) -> str:
    """Return the key of a control of card ``i``."""
    return f"card:{i}:{key}"


def param(i: int, stat: str, key: str) -> str:
    """Return the key of a statistic's own control in card ``i``."""
    return card(i, f"stat:{stat}:{key}")


def step(i: int, step_: str, key: str) -> str:
    """Return the key of a step's own control in card ``i``."""
    return card(i, f"step:{step_}:{key}")


def section(i: int) -> str:
    """Return the section of card ``i``'s controls."""
    return f"card:{i}"


def card_of(section_: str) -> int | None:
    """Return the number of the card a section holds (None: not a card's)."""
    head, _, number = section_.partition(":")
    return int(number) if head == "card" and number.isdigit() else None


def is_card(key: str) -> bool:
    """Return whether a key is a card's control."""
    return key.startswith("card:")


def parse_param(key: str) -> tuple[int, str, str] | None:
    """Return a statistic's own control's card, statistic and own key (None: another key)."""
    parts = key.split(":", 4)
    if (
        len(parts) == 5
        and parts[0] == "card"
        and parts[2] == "stat"
        and parts[1].isdigit()
    ):
        return int(parts[1]), parts[3], parts[4]
    return None


def level(i: int, axis: str) -> str:
    """Return the key of card ``i``'s choice of the group of ``axis`` it is compared with."""
    return card(i, f"level:{axis}")


def is_switch(key: str) -> bool:
    """Return whether a key is a card's switch (on or off)."""
    return is_card(key) and key.endswith(":on")


def under(values: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    """Return the values whose key starts with ``prefix``, by the rest of their key."""
    return {
        key[len(prefix) :]: value
        for key, value in values.items()
        if key.startswith(prefix)
    }


def page_values(values: Mapping[str, Any]) -> dict[str, Any]:
    """Return the page-wide values: every control's but the cards' and the charts' own settings."""
    return {
        key: value
        for key, value in values.items()
        if not is_card(key) and not key.startswith("plot:")
    }


def plot(slot: str, key: str) -> str:
    """Return the key of a chart's own setting (the plot level of ``levels``) in ``slot``."""
    return f"plot:{slot}:{key}"


def plot_section(slot: str) -> str:
    """Return the section of a chart's own controls."""
    return f"plot:{slot}"


def plot_of(section_: str) -> str | None:
    """Return the slot of a chart's section (None: not a chart's)."""
    head, _, slot = section_.partition(":")
    return slot if head == "plot" and slot else None


def view(slot: str) -> str:
    """Return the key of a slot's menu of views."""
    return f"view:{slot}"


def option(slot: str, view_: str, key: str) -> str:
    """Return the key of a view's own control: its slot, the view and the control's key."""
    return f"{slot}.{view_}.{key}"


def options_of(values: Mapping[str, Any], slot: str, view_: str) -> dict[str, Any]:
    """Return a view's own controls' values, by their own keys."""
    return under(values, f"{slot}.{view_}.")


def grid(axis: str) -> str:
    """Return the key of an interval facet's choice of grid."""
    return f"grid:{axis}"


def preset(key: str) -> str:
    """Return the key of a preset's choice."""
    return f"preset:{key}"


def slot_of(key: str) -> str | None:
    """Return the chart (slot) a key belongs to: a chart's own setting, its menu of views, a view's own control; None for a page's or a card's."""
    if key.startswith(("plot:", "view:")):
        return key.split(":")[1]
    if "." in key and not is_card(key):
        return key.split(".")[0]
    return None


def changes_histogram(key: str) -> bool:
    """Return whether a key's change changes the histogram itself (a grid, a preset): the facets' weights follow."""
    return key.startswith(("grid:", "preset:"))


def redraws(key: str, slot: str) -> bool:
    """Return whether a change of ``key`` redraws ``slot``: unless it belongs to another chart."""
    found = slot_of(key)
    return found is None or found == slot
