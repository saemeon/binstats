"""A chart's and a card's own settings: a switch "Own: …" and a copy of a page setting, in force while the switch is on.

A chart's state is the page's settings with the chart's own over them
(``state.view_state(slot=...)``); a card's grouping its own over the chart's
(``state.cascade``). Which settings a chart may set: ``controls.CHART_OWN``.
"""

from collections.abc import Mapping
from typing import Any


def own(key: str) -> str:
    """Return the key of the switch that makes a chart or a card set ``key`` itself."""
    return f"own:{key}"


def overrides(values: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    """Return what a chart or card sets itself: the values under ``prefix`` whose switch "Own: …" is on, by the page's keys."""
    found = {}
    for key, value in values.items():
        if not key.startswith(prefix) or key.startswith(prefix + "own:"):
            continue
        name = key[len(prefix) :]
        if values.get(prefix + own(name)):
            found[name] = value
    return found
