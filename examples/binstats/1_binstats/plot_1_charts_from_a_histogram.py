"""# 🛠 Charts of a Histogram

`binstats.prep_<kind>_plot` computes the statistic a chart needs from a histogram
(quantiles, densities, shares of bins) and returns the chart's table; then
`binstats.charts.plot_<kind>` draws it with matplotlib. The table can be saved for another tool.
"""

# %%
import numpy as np
import pandas as pd

import binstats
from binstats import charts

rng = np.random.default_rng(5)

# a histogram of temperatures per month, in bins of 1 °C
n = 80_000
readings = pd.DataFrame(
    {"date": rng.choice(pd.date_range("2022-01-01", periods=36, freq="MS"), n)}
)
month, year = readings["date"].dt.month, readings["date"].dt.year
season = 10 - 11 * np.cos(2 * np.pi * (month - 1) / 12)
readings["temperature"] = rng.normal(season + (year - 2022), 4)
edges = [-np.inf, *range(-20, 41), np.inf]
h = binstats.histogram(readings, {"date": None, "temperature": edges})

# %%
# ## Fan
table = binstats.prep_fan_plot(h, "temperature", quantiles="deciles")
fig = charts.plot_fan(table, percent=False)
fig.axes[0].set_title("Temperature in °C: percentile bands")
# saved for another tool: table.to_csv("temperature_fan.csv", index=False)

# %%
# ## Ridges by quarter
grid = np.arange(-19.5, 40, 1.0)  # bin midpoints, no open bin
table = binstats.prep_ridge_plot(h, "temperature", grid, freq="Q")
fig = charts.plot_ridge(table, percent=False)
fig.axes[0].set_title("Temperature in °C by quarter")

# %%
# ## Frost, cool and warm
bands = [-np.inf, -5, 0, 10, 20, np.inf]
table = binstats.prep_shares_plot(h, "temperature", bands, pivot=0.0, percent=False)
fig = charts.plot_shares(table, kind="bar", percent=False)
fig.axes[0].set_title("Below and above freezing, °C")

# %%
# ## Density over time, in classes
cells = np.arange(-19, 40, 3)  # 3 °C, on the histogram's grid
table = binstats.prep_heatmap_plot(h, "temperature", cells, levels=5, percent=False)
fig = charts.plot_heatmap(table, legend=True, percent=False)
fig.axes[0].set_title("Density of the temperature")
