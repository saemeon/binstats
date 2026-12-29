"""# Use Data That Is Binned Already

Published statistics often come as counts per band. Name the columns as binstats expects,
and every function works.
"""

# %%
# ## A published table
# Trains per band of delay, in minutes. The last band is open.
import numpy as np
import pandas as pd

import binstats

published = pd.DataFrame(
    {
        "line": ["red"] * 4 + ["blue"] * 4,
        "from": [-10, 0, 5, 15] * 2,
        "to": [0, 5, 15, None] * 2,
        "trains": [300, 500, 150, 50, 200, 400, 250, 150],
    }
)

# %%
# ## Name the columns
# An axis `delay` has the columns `delay_lo` and `delay_hi`; the measure is `count`. An
# open band ends at infinity.
h = published.rename(columns={"from": "delay_lo", "to": "delay_hi", "trains": "count"})
h = h.assign(
    delay_lo=h["delay_lo"].astype(float), delay_hi=h["delay_hi"].fillna(np.inf)
)
binstats.check(h, level="full")  # raises if something does not fit
binstats.describe(h)

# %%
# ## Ask it
# Between the edges, the trains of a band are taken as evenly spread.
binstats.quantile(h, "delay", 0.5, by="line")

# %%
# ## Quantiles in the open band
# The 90% quantile of the blue line lies in the band without an end, so it is missing.
# With `tail="edge"`, the result is the band's lower edge: read it as "15 or more".
unknown = binstats.quantile(h, "delay", 0.9, by="line")
floor = binstats.quantile(h, "delay", 0.9, by="line", tail="edge")
unknown.merge(floor, on="line", suffixes=("", "_edge"))
