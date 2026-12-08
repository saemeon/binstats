"""# 🛠 Build a Histogram and Compute Statistics

A panel of units (one row each) becomes a histogram: counts and sums per cell of
month, size class and growth bin. Statistics come from the histogram alone, here with
pandas; the same calls run on Polars and Spark frames.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import binstats

rng = np.random.default_rng(4)

# %%
# ## A panel and its histogram
# Growth bins of 0.25 pp with open outer bins; month and size class are categories
# (`None`).
n = 60_000
panel = pd.DataFrame(
    {
        "date": rng.choice(pd.date_range("2024-01-01", periods=12, freq="MS"), n),
        "size": rng.choice(["small", "large"], n),
    }
)
panel["yoy"] = rng.normal(np.where(panel["size"] == "large", 0.018, 0.012), 0.015)
edges = [-np.inf, *np.round(np.arange(-0.05, 0.1001, 0.0025), 4), np.inf]
h = binstats.histogram(
    panel, {"date": None, "size": None, "yoy": edges}, ["count", "sum_yoy"]
)
h.head()

# %%
# ## Quantiles and means per group
# `by` names the groups; the other axes are summed out.
median = binstats.quantile(h, "yoy", 0.5, by=["date", "size"], name="median")
mean = binstats.average(h, "yoy", by=["date", "size"])
median.merge(mean, on=["date", "size"]).head()

# %%
# ## Measures from a statistic's result
# Shape measures read a quantile result: compute the quantiles once, then the measures.
q = binstats.quantile(h, "yoy", binstats.QUANTILE_SHAPE_LEVELS, by="size")
binstats.quantile_shape(q)

# %%
# ## Coarser bins, quarters, a filter
# `rebin` merges bins along an axis (the new edges must be old ones) or times into
# periods; `filter` keeps the cells that match.
bands = binstats.rebin(h, "yoy", [-np.inf, -0.0025, 0.0025, 0.02, np.inf])
quarters = binstats.rebin(bands, "date", freq="Q")
binstats.filter(quarters, size="large", sort=True).head()

# %%
# ## Change against a reference
# The median's change since January, split into the mix of size classes (composition)
# and the change within each size (structure).
change = binstats.decompose_quantile(
    h, "yoy", along="date", ref=pd.Timestamp("2024-01-01"), group="size"
)
change.groupby("date")[["composition", "structure", "difference"]].sum().head()

# %%
# ## Median by size class over time
fig, ax = plt.subplots()
for size, d in median.groupby("size"):
    ax.plot(d["date"], 100 * d["median"], label=size)
ax.set_ylabel("%")
_ = plt.legend()
