"""binstats.normalize and binstats.reweight."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

import binstats
from binstats._axes import references


def _hist(time: str, group: str, weights: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": time,
            "g": group,
            "x_lo": [0.0, 1.0],
            "x_hi": [1.0, 2.0],
            "count": weights,
        }
    )


@pytest.fixture
def h():
    # group a lives in the lower bin, b in the upper; a's share falls from
    # 1/2 to 1/4
    return pd.concat(
        [
            _hist("t0", "a", [10.0, 0.0]),
            _hist("t0", "b", [0.0, 10.0]),
            _hist("t1", "a", [5.0, 0.0]),
            _hist("t1", "b", [0.0, 15.0]),
        ],
        ignore_index=True,
    )


def test_normalize_adds_shares_within_by(h):
    out = binstats.normalize(h, by="date")
    assert out.groupby("date")["share"].sum().tolist() == [1.0, 1.0]
    assert binstats.measures(out.columns) == ["count", "share"]
    overall = binstats.normalize(h, weight="count", name="share_all")
    assert overall["share_all"].sum() == pytest.approx(1.0)


def test_normalize_to_a_reference_level(h):
    out = binstats.normalize(h, by=["date", "g"], ref="t0", along="date")
    t1 = out[out["date"] == "t1"].set_index("g")["share"]
    assert t1.groupby("g").sum().tolist() == [0.5, 1.5]  # 5/10 and 15/10
    with pytest.raises(ValueError, match="not in the data"):
        binstats.normalize(h, by="date", ref="t9", along="date")
    with pytest.raises(ValueError, match="in by"):
        binstats.normalize(h, by="g", ref="t0", along="date")


def test_normalize_on_polars(h):
    new = binstats.normalize(pl.from_pandas(h), by="date").to_pandas()
    pd.testing.assert_frame_equal(new, binstats.normalize(h, by="date"))


def test_reweight_keeps_base_shares_and_period_totals(h):
    fixed = binstats.reweight(h, group="g", ref="t0", along="date")
    t1 = fixed[fixed["date"] == "t1"]
    assert np.allclose(t1.groupby("g")["count"].sum(), [10.0, 10.0])
    # fixed composition: the actual median rises with b's share, the held one not
    actual = binstats.quantile(h, "x", by="date").set_index("date")["value"]
    held = binstats.quantile(fixed, "x", by="date").set_index("date")["value"]
    assert actual["t1"] > held["t1"]
    assert held["t1"] == pytest.approx(held["t0"])


def test_reweight_to_the_pooled_composition(h):
    # pooled: a has 15 of 40, b 25 of 40, at every date
    fixed = binstats.reweight(h, group="g", ref="pooled", along="date")
    by_date = fixed.pivot_table("count", "date", "g", aggfunc="sum")
    assert np.allclose(by_date.loc["t0"], [20 * 15 / 40, 20 * 25 / 40])
    assert np.allclose(by_date.loc["t1"], [20 * 15 / 40, 20 * 25 / 40])
    lazy = binstats.reweight(
        pl.from_pandas(h).lazy(), group="g", ref="pooled", along="date"
    )
    assert lazy.collect()["count"].sum() == pytest.approx(40.0)


def test_reweight_needs_its_reference(h):
    with pytest.raises(ValueError, match="not in the data"):
        binstats.reweight(h, group="g", ref="t9", along="date")


def test_references():
    months = pd.to_datetime(["2023-01-01", "2023-02-01", "2024-01-01", "2024-03-01"])
    yoy = references(months, pd.DateOffset(months=12))
    assert yoy == {months[2]: months[0]}  # March 2024 has no March 2023
    dates = [m.date() for m in months]
    assert references(dates, pd.DateOffset(months=12)) == {dates[2]: dates[0]}
    assert references(["a", "b"], "a") == {"a": "a", "b": "a"}
    assert references([1, 2, 3], lambda v: v - 1) == {2: 1, 3: 2}


def test_concat(h):
    large = h[h["g"] == "b"]
    both = binstats.concat({"all": h, "b": large}, axis="sample")
    assert both.columns.tolist() == ["sample", *h.columns]
    assert both["sample"].value_counts().to_dict() == {"all": 8, "b": 4}  # b in both
    assert binstats.axes(both.columns)["sample"] == ["sample"]
    with pytest.raises(ValueError, match="other columns"):
        binstats.concat({"x": h, "y": h.drop(columns="g")}, axis="sample")
    with pytest.raises(ValueError, match="already have"):
        binstats.concat({"x": h}, axis="g")
    new = binstats.concat({"x": pl.from_pandas(h)}, axis="sample")
    assert new.columns[0] == "sample"
