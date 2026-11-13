"""binstats on a local Spark session."""

import numpy as np
import pandas as pd

import binstats


def test_bin_on_spark_matches_the_other_engines(spark):
    # missing, NaN, outside the edges and the last edge itself: null edges everywhere
    grid = (0.0, 1.0, 2.0)
    values = [0.5, 1.0, float("nan"), None, 5.0, -1.0, 2.0]
    df = spark.createDataFrame([(v,) for v in values], "x double")
    out = [(r["x_lo"], r["x_hi"]) for r in binstats.bin(df, {"x": grid}).collect()]
    eager = binstats.bin(pd.DataFrame({"x": values}), {"x": grid})
    expected = [
        (None if np.isnan(a) else a, None if np.isnan(b) else b)
        for a, b in zip(eager["x_lo"], eager["x_hi"], strict=True)
    ]
    assert out == expected
    assert out[:2] == [(0.0, 1.0), (1.0, 2.0)]
    assert all(e == (None, None) for e in out[2:])
