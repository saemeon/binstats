"""# Draw a Distribution over Time

Four charts show how a distribution changes. Each takes the histogram and
the axis to measure.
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
fig = charts.plot_fan(h, "delay", quantiles="deciles")
fig.axes[0].set_title("Delay in minutes: percentile bands")

# %%
# ## Shares: early, on time, late
# Good for ranges that mean something. With `pivot`, the stacks part at a value.
bands = [-np.inf, 0, 5, 15, np.inf]
fig = charts.plot_shares(h, "delay", bands, pivot=0.0, kind="bar")
fig.axes[0].set_title("Share of trains by delay in minutes")

# %%
# ## Heatmap: the whole distribution
# Good for many periods.
cells = np.arange(-10, 41, 2)
fig = charts.plot_heatmap(h, "delay", cells, levels=5, legend=True)
fig.axes[0].set_title("Density of the delay in minutes")

# %%
# ## Ridges: one curve per period
# Good for the shape, with few periods.
grid = np.arange(-9.5, 40, 1.0)
fig = charts.plot_ridge(h, "delay", grid, freq="Y")
fig.axes[0].set_title("Delay in minutes by year")

# %%
# ## Draw with another tool
# `to_arrays` splits a result into plain arrays, one pair per period.
deciles = binstats.quantile(h, "delay", np.arange(0.1, 1, 0.1), by="date")
arrays = binstats.to_arrays(deciles, "q", by="date")
levels, values = next(iter(arrays.values()))  # the first month
dict(zip(levels.round(1).tolist(), values.round(1).tolist(), strict=True))
