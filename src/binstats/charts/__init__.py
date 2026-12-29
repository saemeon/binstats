"""Charts of distributions: fan, ridgeline, shares, heatmap, with matplotlib or plotly.

Each chart has ``<kind>_table``, which returns the table it is drawn from (a plain
pandas frame); ``plot_<kind>`` draws from the inputs or from that table with
matplotlib, ``plotly_<kind>`` with plotly.
``binstats.prep_<kind>_plot`` builds the table from a histogram. Needs matplotlib
(the ``charts`` extra), and plotly for ``plotly_<kind>`` (the ``plotly`` extra);
``import binstats`` does not import this package.
"""

from .._extras import require

require("charts", "matplotlib")

from ._plotly import plotly_fan, plotly_heatmap, plotly_ridge, plotly_shares
from .fan import fan_table, plot_fan
from .heatmap import heatmap_table, plot_heatmap
from .ridge import plot_ridge, ridge_table
from .shares import plot_shares, shares_table

__all__ = [
    "fan_table",
    "heatmap_table",
    "plot_fan",
    "plot_heatmap",
    "plot_ridge",
    "plot_shares",
    "plotly_fan",
    "plotly_heatmap",
    "plotly_ridge",
    "plotly_shares",
    "ridge_table",
    "shares_table",
]
