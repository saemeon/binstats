"""Export: a statistic's result as numpy arrays per group, the same on every engine."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

import binstats

H = pd.DataFrame(
    {
        "date": pd.to_datetime(["2024-01-01"] * 3 + ["2024-02-01"] * 3).astype(
            "datetime64[ms]"
        ),
        "g": ["a", "a", "a", "a", "a", "b"],
        "x_lo": [-np.inf, 0.0, 1.0, -np.inf, 0.0, 0.0],
        "x_hi": [0.0, 1.0, np.inf, 0.0, 1.0, 1.0],
        "count": [1, 6, 1, 0, 4, 0],
    }
)
Q = [0.1, 0.5, 0.9]
BY = ["date", "g"]
JAN_A = (np.datetime64("2024-01-01", "ms"), "a")


def _native(engine):
    if engine == "polars":
        return pl.from_pandas(H)
    if engine == "polars_lazy":
        return pl.from_pandas(H).lazy()
    return H


@pytest.mark.parametrize("engine", ["pandas", "polars", "polars_lazy"])
def test_export_splits_the_quantiles_per_group(engine):
    result = binstats.quantile(_native(engine), "x", Q, by=BY)
    out = binstats.to_arrays(result, "q", by=BY)
    long = binstats.quantile(H, "x", Q, by=BY, sort=True)
    for (date, g), (q, values) in out.items():
        assert q.tolist() == Q
        expected = long[(long["date"] == date) & (long["g"] == g)]["value"].to_numpy()
        np.testing.assert_allclose(values, expected.astype(float))


def test_keys_are_numpy_sorted_and_keep_the_date_unit():
    out = binstats.to_arrays(binstats.quantile(H, "x", Q, by=BY), "q", by=BY)
    keys = list(out)
    assert keys == sorted(keys)
    assert all(isinstance(d, np.datetime64) for d, _ in keys)
    assert np.datetime_data(keys[0][0].dtype)[0] == "ms"


def test_null_values_are_nan_and_groups_add_missing_ones():
    result = binstats.quantile(H, "x", Q, by=BY)
    _q, jan = binstats.to_arrays(result, "q", by=BY)[JAN_A]
    assert np.isnan(jan[0]) and np.isnan(jan[2]) and jan[1] == pytest.approx(0.5)
    groups = binstats.total(H, "x", by=BY)
    every = binstats.to_arrays(result, "q", by=BY, groups=groups)
    feb_b = every[(np.datetime64("2024-02-01", "ms"), "b")]
    assert feb_b[0].tolist() == Q and np.isnan(feb_b[1]).all()


def test_any_statistic_and_without_by():
    grid = [0.25, 0.5, 0.75]
    dens = binstats.density(H, "x", grid)
    (key, (points, values)), *rest = binstats.to_arrays(
        dens, "x", value="density"
    ).items()
    assert key == () and not rest
    assert points.tolist() == grid and np.isfinite(values).all()


def test_duplicate_rows_raise():
    result = binstats.quantile(H, "x", Q, by=BY)
    with pytest.raises(ValueError, match="several rows"):
        binstats.to_arrays(result, "q", by=["g"])


def test_bins_as_along():
    m = binstats.mass(H, "x", [-np.inf, 0.0, 1.0, np.inf], by="g")
    out = binstats.to_arrays(m, ("x_lo", "x_hi"), by="g", value="count")
    bounds, values = out[("a",)]
    assert bounds.shape == (3, 2)
    assert bounds[:, 0].tolist() == [-np.inf, 0.0, 1.0]
    assert values.tolist() == [1.0, 10.0, 1.0]
