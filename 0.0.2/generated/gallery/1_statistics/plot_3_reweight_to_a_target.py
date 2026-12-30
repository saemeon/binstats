"""# Reweight to a Target

The records hold too many trains of one line. `reweight` gives each group the share it
should have: a share you know, or the share of another period.
"""

# %%
# ## The histogram
# The blue line is later. It has 20% of the records in January and 40% in February.
import numpy as np
import pandas as pd

import binstats

rng = np.random.default_rng(3)
n = 80_000
trains = pd.DataFrame({"month": rng.choice(["January", "February"], n)})
blue = rng.random(n) < np.where(trains["month"] == "January", 0.2, 0.4)
trains["line"] = np.where(blue, "blue", "red")
trains["delay"] = rng.gumbel(2, 4, n) + 5 * blue
edges = [-np.inf, *range(-10, 61), np.inf]
h = binstats.histogram(trains, {"month": None, "line": None, "delay": edges})

# as it is: February looks later
binstats.quantile(h, "delay", 0.5, by="month")

# %%
# ## To known shares
# In truth, 30% of the trains run on the blue line. The delays per line did not change,
# so the two months now have nearly the same median.
target = {"red": 0.7, "blue": 0.3}
weighted = binstats.reweight(h, group="line", ref=target, along="month")
binstats.quantile(weighted, "delay", 0.5, by="month")

# %%
# ## To the mix of another month
# Without a target table: hold the shares of January.
fixed = binstats.reweight(h, group="line", ref="January", along="month")
binstats.quantile(fixed, "delay", 0.5, by="month")
