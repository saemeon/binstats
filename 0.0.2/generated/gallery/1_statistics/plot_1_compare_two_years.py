"""# Compare Two Years

Did trains get later, by how much, and where in the distribution? Three functions answer
this from the histogram: `distance`, `quantile_curves` and `share_above`.
"""

# %%
# ## The histogram
# In 2025 every train is 1 minute later, and one in ten trains 15 minutes more.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import binstats

rng = np.random.default_rng(1)
n = 100_000
trains = pd.DataFrame({"year": rng.choice([2024, 2025], n)})
new = trains["year"] == 2025
trains["delay"] = rng.gumbel(3, 4, n) + new * (1 + 15 * (rng.random(n) < 0.1))
edges = [-np.inf, *range(-10, 61), np.inf]
h = binstats.histogram(trains, {"year": None, "delay": edges})

# %%
# ## How far apart are the two years?
# `wasserstein` is the average distance a train moves, in minutes: here 1 + 0.1 * 15.
# `ks` is the largest gap between the two cumulative distributions.
binstats.distance(h, "delay", along="year", ref=2024)

# %%
# ## Which trains got later?
# The median moves by less than two minutes; the late trains move by seven.
levels = np.arange(0.05, 1, 0.05)
curve = binstats.quantile_curves(h, "delay", levels, along="year", ref=2024)
curve.head()

# %%
fig, ax = plt.subplots()
ax.plot(curve["q"], curve["difference"])
ax.set_xlabel("quantile")
_ = ax.set_ylabel("change in minutes")

# %%
# ## How many trains are 5 minutes late or more?
# Exact, since 5 is an edge of the histogram.
binstats.share_above(h, "delay", 5, by="year")
