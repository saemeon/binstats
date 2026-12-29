"""# Make the Charts Interactive

`charts.plotly_<kind>` draws the same table with plotly: point at the chart to read
values, drag to zoom. It needs the extra `plotly`.
"""

# %%
# ## The histogram
import numpy as np
import pandas as pd

import binstats
from binstats import charts

rng = np.random.default_rng(5)
n = 60_000
months = pd.date_range("2024-01-01", periods=24, freq="MS")
step = rng.integers(0, 24, n)
trains = pd.DataFrame({"date": months[step], "delay": rng.gumbel(3 + step / 12, 4)})
edges = [-np.inf, *range(-10, 61), np.inf]
h = binstats.histogram(trains, {"date": None, "delay": edges})

# %%
# ## Fan
table = binstats.prep_fan_plot(h, "delay", quantiles="deciles")
charts.plotly_fan(table, title="Delay in minutes", percent=False, value_fmt=".0f")

# %%
# ## Shares
bands = [-np.inf, 0, 5, 15, np.inf]
table = binstats.prep_shares_plot(h, "delay", bands, percent=False)
charts.plotly_shares(table, title="Share of trains by delay in minutes")
