"""# Explain a Change

The median delay rose. Did the trains get later, or are there more trains of the kind
that is often late? `decompose_quantile` splits the change into these two parts.
"""

# %%
# ## The histogram
# Long journeys are later than short ones. In 2025 there are more long journeys
# (composition), and each long journey is 2 minutes later (structure).
import numpy as np
import pandas as pd

import binstats

rng = np.random.default_rng(2)
n = 100_000
trains = pd.DataFrame({"year": rng.choice([2024, 2025], n)})
new = trains["year"] == 2025
long = rng.random(n) < np.where(new, 0.5, 0.3)
trains["journey"] = np.where(long, "long", "short")
trains["delay"] = rng.gumbel(2, 4, n) + long * (4 + 2 * new)
edges = [-np.inf, *range(-10, 61), np.inf]
h = binstats.histogram(
    trains, {"year": None, "journey": None, "delay": edges}, ["count", "sum_delay"]
)
binstats.quantile(h, "delay", 0.5, by="year")

# %%
# ## Split the change of the median
# One row per group. `composition` is the part of the mix, `structure` the part of the
# delays within the group.
parts = binstats.decompose_quantile(
    h, "delay", 0.5, along="year", ref=2024, group="journey"
)
parts[["journey", "composition", "structure", "difference"]]

# %%
# ## The parts add up
# Their sum is the change of the median, exactly. Read the composition as a sum over
# the groups: the shares add up to one, so a single group's part has no meaning alone.
parts[["composition", "structure", "difference"]].sum()

# %%
# ## The same for the mean
# `decompose_mean` reads the stored sums, so it needs `sum_delay`.
mean = binstats.decompose_mean(h, "delay", along="year", ref=2024, group="journey")
mean[["composition", "structure", "difference"]].sum()
