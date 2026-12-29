"""# 🛠 Build a Histogram and Compute Statistics

Temperature readings (one row each) become a histogram: counts and sums per cell of
month, place and temperature bin. Statistics come from the histogram alone, here with
pandas; the same calls run on Polars and Spark frames.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import binstats

rng = np.random.default_rng(4)

# %%
# ## The readings and their histogram
# Temperature bins of 1 °C with open outer bins; month and place keep their values
# (`None`).
n = 60_000
readings = pd.DataFrame(
    {
        "date": rng.choice(pd.date_range("2024-01-01", periods=12, freq="MS"), n),
        "place": rng.choice(["coast", "mountain"], n),
    }
)
season = 10 - 9 * np.cos(2 * np.pi * (readings["date"].dt.month - 1) / 12)
readings["temperature"] = rng.normal(season - 7 * (readings["place"] == "mountain"), 4)
edges = [-np.inf, *range(-20, 41), np.inf]
h = binstats.histogram(
    readings,
    {"date": None, "place": None, "temperature": edges},
    ["count", "sum_temperature"],
)
h.head()

# %%
# ## Quantiles and means per group
# `by` names the groups; the other axes are summed out.
median = binstats.quantile(h, "temperature", 0.5, by=["date", "place"], name="median")
mean = binstats.average(h, "temperature", by=["date", "place"])
median.merge(mean, on=["date", "place"]).head()

# %%
# ## Measures from a statistic's result
# Shape measures read a quantile result: compute the quantiles once, then the measures.
q = binstats.quantile(h, "temperature", binstats.QUANTILE_SHAPE_LEVELS, by="place")
binstats.quantile_shape(q)

# %%
# ## Coarser bins, quarters, a filter
# `rebin` merges bins along an axis (the new edges must be old ones) or times into
# periods; `filter` keeps the cells that match.
bands = binstats.rebin(h, "temperature", [-np.inf, 0, 10, 20, np.inf])
quarters = binstats.rebin(bands, "date", freq="Q")
binstats.filter(quarters, place="coast", sort=True).head()

# %%
# ## Change against a reference
# The median's change since January, split into the mix of places (composition)
# and the change within each place (structure).
change = binstats.decompose_quantile(
    h, "temperature", along="date", ref=pd.Timestamp("2024-01-01"), group="place"
)
change.groupby("date")[["composition", "structure", "difference"]].sum().head()

# %%
# ## Median by place over time
fig, ax = plt.subplots()
for place, d in median.groupby("place"):
    ax.plot(d["date"], d["median"], label=place)
ax.set_ylabel("°C")
_ = plt.legend()
