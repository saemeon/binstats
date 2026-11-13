"""Charts of distributions with matplotlib: fan, ridgeline, shares, heatmap.

Each chart has ``<kind>_table``, which returns the table it is drawn from (a plain
pandas frame), and ``plot_<kind>``, which draws from the inputs or from that table.
``binstats.prep_<kind>_plot`` builds the table from a histogram. Needs matplotlib
(the ``charts`` extra); ``import binstats`` does not import this package.
"""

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
    "ridge_table",
    "shares_table",
]
