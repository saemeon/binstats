"""binstats statistics against frozen results.

``data/histogram_stats/`` holds a histogram (two groups, four months, empty bins as
gaps, open tails) and the expected result of each statistic.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import binstats

DATA = Path(__file__).parent / "data" / "histogram_stats"
BY = ["date", "size"]


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, parse_dates=["date"], float_precision="round_trip")


@pytest.fixture(scope="module")
def h():
    return _read("histogram.csv")


def _same(new: pd.DataFrame, name: str) -> None:
    expected = _read(name)
    pd.testing.assert_frame_equal(
        new[list(expected.columns)].reset_index(drop=True),
        expected,
        check_dtype=False,
        rtol=1e-12,
    )


def test_total(h):
    _same(binstats.total(h, "yoy", by=BY), "total.csv")


def test_mass_on_the_grid(h):
    edges = [-np.inf, -0.00025, 0.00025, np.inf]
    _same(binstats.mass(h, "yoy", edges, by=BY), "mass.csv")


def test_mass_interpolated_and_refused(h):
    edges = [-np.inf, -0.02, 0.0, 0.03, np.inf]
    with pytest.raises(ValueError, match="does not resolve"):
        binstats.mass(h, "yoy", edges, by=BY)
    _same(
        binstats.mass(h, "yoy", edges, by=BY, interpolate=True),
        "mass_interpolated.csv",
    )
    assert binstats.unresolved(h, "yoy", edges) == [-0.02, 0.0, 0.03]


@pytest.mark.parametrize("smooth", [0.0, 0.004])
def test_density(h, smooth):
    grid = np.round(np.arange(-0.04, 0.0401, 0.002), 6)
    _same(
        binstats.density(h, "yoy", grid, by=BY, smooth=smooth), f"density_{smooth}.csv"
    )


def test_boxplot(h):
    _same(binstats.boxplot(h, "yoy", by=BY), "boxplot.csv")


def test_quantile_and_weight(h):
    q = [0.1, 0.5, 0.9]
    new = binstats.quantile(h, "yoy", q, by=BY).sort_values(["date", "size", "q"])
    _same(new, "quantile.csv")
    # another measure as the weight: proportional here, so the same quantiles
    by_sum = binstats.quantile(
        h.assign(sum_w=2.5 * h["count"]), "yoy", q, by=BY, weight="sum_w"
    )
    by_sum = by_sum.sort_values(["date", "size", "q"])
    assert np.allclose(by_sum["value"], new["value"], rtol=1e-12, equal_nan=True)


def test_no_other_axes():
    h = pd.DataFrame({"x_lo": [0.0, 1.0], "x_hi": [1.0, 2.0], "count": [1, 3]})
    assert binstats.total(h, "x")["total"].tolist() == [4]
    assert binstats.mass(h, "x", [0.0, 1.0, 2.0])["count"].tolist() == [1, 3]
