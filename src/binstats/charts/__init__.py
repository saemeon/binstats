"""Charts of distributions: fan, ridgeline, shares, heatmap, with matplotlib or plotly.

``plot_<kind>`` draws a histogram, or numbers of your own, with matplotlib;
``plotly_<kind>`` draws the same with plotly. ``drawn_with`` hands the
numbers to another drawing function, e.g. a house style. Needs matplotlib and
mplchartkit (the ``charts`` extra), and plotly for ``plotly_<kind>`` (the ``plotly`` extra);
``import binstats`` does not import this package.
"""

from .._extras import require

require("charts", "matplotlib")

from ._house import drawn_with
from ._plotly import plotly_fan, plotly_heatmap, plotly_ridge, plotly_shares
from .fan import plot_fan
from .heatmap import plot_heatmap
from .ridge import plot_ridge
from .shares import plot_shares

__all__ = [
    "drawn_with",
    "plot_fan",
    "plot_heatmap",
    "plot_ridge",
    "plot_shares",
    "plotly_fan",
    "plotly_heatmap",
    "plotly_ridge",
    "plotly_shares",
]
