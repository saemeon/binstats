"""# Work with Large Data

Records that do not fit in memory are read once, by Polars or Spark. The histogram is
small; everything after it is fast.
"""

# %%
# ## Records in a file
# This stands in for a file of any size.
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

import binstats

rng = np.random.default_rng(6)
n = 500_000
folder = Path(tempfile.mkdtemp())
pl.DataFrame(
    {"line": rng.choice(["red", "blue"], n), "delay": rng.gumbel(3, 5, n)}
).write_parquet(folder / "trains.parquet")

# %%
# ## Bin while reading
# `scan_parquet` reads nothing yet. The histogram is lazy too: only `collect` runs the
# whole plan, and only the filled cells come into memory.
edges = [-np.inf, *range(-10, 61), np.inf]
trains = pl.scan_parquet(folder / "trains.parquet")
h = binstats.histogram(trains, {"line": None, "delay": edges}, ["count", "sum_delay"])
h = h.collect(engine="streaming")
h.head()

# %%
# ## Save it, and go on from the file
h.write_parquet(folder / "delays.parquet")
saved = pl.scan_parquet(folder / "delays.parquet")
binstats.quantile(saved, "delay", [0.5, 0.9], by="line").collect()

# %%
# ## With Spark
# The calls are the same. The binning and the quantiles run on the cluster:
#
# ```python
# h = binstats.histogram(spark.table("trains"), {"line": None, "delay": edges})
# h.write.parquet("delays.parquet")
# ```
#
# Some statistics, such as `mad`, `gini` and `distance`, collect the histogram to the
# driver, never the records. On Spark 3, switch on
# `spark.sql.execution.arrow.pyspark.enabled`: it makes this transfer much faster.
