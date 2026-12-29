"""Interactive views of binned distributions (``binstats`` histograms) as a Dash app.

Describe each page (``Page``: the histogram, its time axis and weight, filters,
groupings and presets, and a ``Distribution`` or ``Contributions`` to show; optionally a
``MapSpec`` and ``Flows``) and call ``build(pages, title)``; the result is a Dash app.
Every chart is a ``View``, a function from the page's state (``ViewState``) to a
figure, in a slot (the main chart, the distribution, the map, the flows, the weights,
the data); a page offers every view its description and histogram support (``facts``).
Statistics are ``Statistic`` objects, the common ones built on binstats in
``statistics``; steps before and after a statistic are ``Step`` objects (``steps``);
a ``Comparer`` sets a series against a ``Reference`` (another series, a group, a
period: ``comparers``); a ``Card`` composes statistics, a weight, a grouping, steps and
a comparison into series, and inherits the page's settings (``state.cascade``).
Controls are data (``Control``, its keys built in ``keys``): groups of them
(``controls.GROUPS``), each view's, statistic's and step's own, a chart's and a card's
own settings ("Own: …", ``levels``), each kind drawn by ``layout.COMPONENTS``, placed by
an arrangement (``layout.ARRANGEMENTS``: ``sidebar``, ``cockpit`` with a ⚙ on every
chart). A page's values are one store, shared as a link (``?s=``). Pass views,
statistics, steps, the number of cards or an arrangement of your own to ``build``.

Four concerns stay apart: computing (``statistics``, ``steps``, ``compute``: no UI),
configuring (``controls``: what can be set), placing (the arrangement: where), drawing a
control (``COMPONENTS``: how). Layers, each using only those before it: ``spec`` (the
description and its checks), ``keys``, ``levels``, ``statistics``, ``steps``, ``comparers``,
``data`` (load, prepare, select, the memo), ``compute`` (tables), ``figures`` (Plotly), ``state`` (the controls' meaning,
the cards), ``views``, ``controls`` (the controls as data), then ``layout``,
``callbacks`` and ``app`` (Dash). Importing the package does not import Dash; ``build``
does.
"""

from .._extras import require

require("viz", "plotly", "matplotlib")

from . import comparers, controls, keys, levels, statistics, steps
from .controls import GROUPS, Setting
from .spec import (
    MIN_COUNT,
    PERCENT,
    Band,
    Card,
    Comparer,
    Context,
    Contributions,
    Control,
    Distribution,
    Facet,
    Flows,
    Geography,
    Grid,
    MapSpec,
    Measures,
    Page,
    Preset,
    Reference,
    Statistic,
    Step,
    TimeAxis,
    check,
    validate,
)
from .state import ViewState
from .views import SLOTS, VIEWS, View, facts, offered

__all__ = [
    "GROUPS",
    "MIN_COUNT",
    "PERCENT",
    "SLOTS",
    "VIEWS",
    "Band",
    "Card",
    "Comparer",
    "Context",
    "Contributions",
    "Control",
    "Distribution",
    "Facet",
    "Flows",
    "Geography",
    "Grid",
    "MapSpec",
    "Measures",
    "Page",
    "PageError",
    "Preset",
    "Reference",
    "Setting",
    "Statistic",
    "Step",
    "TimeAxis",
    "View",
    "ViewState",
    "build",
    "check",
    "comparers",
    "controls",
    "facts",
    "keys",
    "levels",
    "offered",
    "statistics",
    "steps",
    "validate",
]


def __getattr__(name: str) -> object:
    """Import the Dash app only when it is asked for (``build``, ``PageError``)."""
    if name in ("build", "PageError"):
        require("viz", "dash")
        from . import app

        return getattr(app, name)
    raise AttributeError(name)
