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

# a histogram of yoy growth per month, with a spike at zero
n = 80_000
panel = pd.DataFrame(
    {"date": rng.choice(pd.date_range("2022-01-01", periods=36, freq="MS"), n)}
)
panel["yoy"] = rng.normal(0.015, 0.015, n)
panel.loc[rng.random(n) < 0.2, "yoy"] = 0.0
edges = [-np.inf, -0.0025, 0.0025, *np.round(np.arange(0.005, 0.1001, 0.0025), 4)]
edges = sorted({*np.round(np.arange(-0.05, 0.0, 0.0025), 4), *edges, np.inf})
h = binstats.histogram(panel, {"date": None, "yoy": edges})

# %%
# ## Fan
table = binstats.prep_fan_plot(h, "yoy", quantiles="deciles")
fig = charts.plot_fan(table)
fig.axes[0].set_title("Growth: percentile bands")
# saved for another tool: table.to_csv("growth_fan.csv", index=False)

# %%
# ## Ridges by year, the zero bin left out of the curves
grid = np.round(np.arange(-0.04875, 0.1, 0.0025), 5)  # bin midpoints, no open bin
table = binstats.prep_ridge_plot(h, "yoy", grid, freq="Y", drop=[(-0.0025, 0.0025)])
fig = charts.plot_ridge(table)
fig.axes[0].set_title("Growth by year")

# %%
# ## Falls, no change and rises
bands = [-np.inf, -0.02, -0.0025, 0.0025, 0.02, 0.05, np.inf]
table = binstats.prep_shares_plot(h, "yoy", bands, pivot=0.0)
fig = charts.plot_shares(table, kind="bar")
fig.axes[0].set_title("Falls, no change and rises")

# %%
# ## Density over time, in classes
cells = np.round(np.arange(-0.0475, 0.1, 0.01), 4)  # 1 pp, on the histogram's grid
table = binstats.prep_heatmap_plot(h, "yoy", cells, levels=5)
fig = charts.plot_heatmap(table, legend=True)
fig.axes[0].set_title("Density of growth")
