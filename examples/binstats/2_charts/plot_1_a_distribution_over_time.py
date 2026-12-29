"""# Draw a Distribution over Time

Four charts show how a distribution changes. Each takes two steps: `prep_<kind>_plot`
computes the chart's table from the histogram, `charts.plot_<kind>` draws it.
"""

# %%
# ## The histogram
# Delays grow slowly over three years and are higher in winter.
import numpy as np
import pandas as pd

import binstats
from binstats import charts

rng = np.random.default_rng(4)
n = 120_000
months = pd.date_range("2023-01-01", periods=36, freq="MS")
step = rng.integers(0, 36, n)
winter = np.cos(2 * np.pi * step / 12)
trains = pd.DataFrame(
    {"date": months[step], "delay": rng.gumbel(3 + step / 12 + 1.5 * winter, 4)}
)
edges = [-np.inf, *range(-10, 61), np.inf]
h = binstats.histogram(trains, {"date": None, "delay": edges})

# %%
# ## Fan: quantiles as bands
# Good for the level and the width.
table = binstats.prep_fan_plot(h, "delay", quantiles="deciles")
fig = charts.plot_fan(table, percent=False)
fig.axes[0].set_title("Delay in minutes: percentile bands")

# %%
# ## Shares: early, on time, late
# Good for ranges that mean something. With `pivot`, the stacks part at a value.
bands = [-np.inf, 0, 5, 15, np.inf]
table = binstats.prep_shares_plot(h, "delay", bands, pivot=0.0, percent=False)
fig = charts.plot_shares(table, kind="bar", percent=False)
fig.axes[0].set_title("Share of trains by delay in minutes")

# %%
# ## Heatmap: the whole distribution
# Good for many periods.
cells = np.arange(-10, 41, 2)
table = binstats.prep_heatmap_plot(h, "delay", cells, levels=5, percent=False)
fig = charts.plot_heatmap(table, legend=True, percent=False)
fig.axes[0].set_title("Density of the delay in minutes")

# %%
# ## Ridges: one curve per period
# Good for the shape, with few periods.
grid = np.arange(-9.5, 40, 1.0)
table = binstats.prep_ridge_plot(h, "delay", grid, freq="Y")
fig = charts.plot_ridge(table, percent=False)
fig.axes[0].set_title("Delay in minutes by year")

# %%
# ## Save the table
# The table is a plain pandas frame with everything the chart shows. Save it to draw the
# chart with another tool.
table.head()
