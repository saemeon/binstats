"""binstats.normalize and binstats.reweight."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

import binstats
from binstats import _axes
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
    assert _axes.measures(out.columns) == ["count", "share"]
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


def _by_date(out):
    return out.pivot_table("count", "date", "g", aggfunc="sum")


def test_reweight_to_a_fixed_target(h):
    # t0: a 0.25 * 20 / 10 = 0.5, b 0.75 * 20 / 10 = 1.5; t1: both 1
    out = binstats.reweight(h, group="g", ref={"a": 0.25, "b": 0.75}, along="date")
    assert np.allclose(_by_date(out).loc["t0"], [5.0, 15.0])
    assert np.allclose(_by_date(out).loc["t1"], [5.0, 15.0])


def test_reweight_to_a_target_per_level(h):
    target = pd.DataFrame(
        {
            "date": ["t0", "t0", "t1", "t1"],
            "g": ["a", "b"] * 2,
            "share": [0.5, 0.5, 0.4, 0.6],
        }
    )
    out = binstats.reweight(h, group="g", ref=target, along="date")
    assert np.allclose(_by_date(out).loc["t0"], [10.0, 10.0])
    assert np.allclose(_by_date(out).loc["t1"], [8.0, 12.0])
    with pytest.raises(ValueError, match="no shares for the levels"):
        binstats.reweight(
            h, group="g", ref=target[target["date"] == "t0"], along="date"
        )


def test_reweight_to_a_target_with_pooled_observed_shares(h):
    # pooled: a 15, b 25 of 40; factors a 0.5 * 40 / 15 = 4/3, b 0.5 * 40 / 25 = 0.8
    # t0: a 40/3, b 8, rescaled to the total 20 by 15/16: a 12.5, b 7.5
    # t1: a 20/3, b 12, rescaled to 20 by 15/14: a 100/14, b 180/14
    out = binstats.reweight(
        h, group="g", ref={"a": 0.5, "b": 0.5}, along="date", observed="pooled"
    )
    assert np.allclose(_by_date(out).loc["t0"], [12.5, 7.5])
    assert np.allclose(_by_date(out).loc["t1"], [100 / 14, 180 / 14])


def test_reweight_to_a_target_without_along(h):
    # one level: a 15, b 25 of 40 -> 20 and 20; factors a 4/3, b 0.8 at both dates
    out = binstats.reweight(
        h, group="g", ref=pl.DataFrame({"g": ["a", "b"], "share": [0.5, 0.5]})
    )
    assert np.allclose(_by_date(out).loc["t0"], [40 / 3, 8.0])
    assert np.allclose(_by_date(out).loc["t1"], [20 / 3, 12.0])
    assert out["count"].sum() == pytest.approx(40.0)


@pytest.fixture
def cross():
    # a 2 x 2 table, total 100; cross-product ratio (10 * 40) / (30 * 20) = 2/3
    return pd.DataFrame(
        {
            "g": ["a", "a", "b", "b"],
            "s": ["S", "L", "S", "L"],
            "count": [10.0, 30.0, 20.0, 40.0],
            "sum_x": [1.0, 3.0, 2.0, 4.0],
        }
    )


def test_reweight_to_joint_target_shares(cross):
    target = pd.DataFrame(
        {
            "g": ["a", "a", "b", "b"],
            "s": ["S", "L", "S", "L"],
            "share": [0.1, 0.2, 0.3, 0.4],
        }
    )
    out = binstats.reweight(cross, group=["g", "s"], ref=target)
    assert out["count"].tolist() == pytest.approx([10.0, 20.0, 30.0, 40.0])
    assert out["sum_x"].tolist() == pytest.approx([1.0, 2.0, 3.0, 4.0])  # 0.1 * 10


def test_reweight_rakes_to_margins(cross):
    # margins all 50: cells x, 50 - x, 50 - x, x, and raking keeps the ratio,
    # x**2 / (50 - x)**2 = 2/3, so x = 50 * r / (1 + r) with r = sqrt(2/3)
    r = np.sqrt(2 / 3)
    x = 50 * r / (1 + r)
    out = binstats.reweight(
        cross,
        group=["g", "s"],
        ref={
            "g": {"a": 0.5, "b": 0.5},
            "s": pd.DataFrame({"s": ["S", "L"], "share": [0.5, 0.5]}),
        },
    )
    assert out["count"].tolist() == pytest.approx([x, 50 - x, 50 - x, x], rel=1e-9)


def test_reweight_raking_raises_without_convergence():
    # a lives only in S, so S cannot hold 0.2 while a holds 0.5
    h = pd.DataFrame({"g": ["a", "b"], "s": ["S", "L"], "count": [10.0, 10.0]})
    margins = {"g": {"a": 0.5, "b": 0.5}, "s": {"S": 0.2, "L": 0.8}}
    with pytest.raises(ValueError, match="did not converge"):
        binstats.reweight(h, group=["g", "s"], ref=margins, max_iter=20)


def test_reweight_to_a_target_validates_it(h):
    with pytest.raises(ValueError, match="add up to 1"):
        binstats.reweight(h, group="g", ref={"a": 0.2, "b": 0.7}, along="date")
    with pytest.raises(ValueError, match="cells without a target share"):
        binstats.reweight(h, group="g", ref={"a": 1.0}, along="date")
    with pytest.raises(ValueError, match="without weight in the data"):
        binstats.reweight(
            h, group="g", ref={"a": 0.2, "b": 0.6, "c": 0.2}, along="date"
        )
    with pytest.raises(ValueError, match="the columns"):
        binstats.reweight(h, group="g", ref=pd.DataFrame({"g": ["a"], "weight": [1.0]}))
    with pytest.raises(ValueError, match="'pooled' needs a target"):
        binstats.reweight(h, group="g", ref="t0", along="date", observed="pooled")
    with pytest.raises(ValueError, match="needs along"):
        binstats.reweight(h, group="g", ref="t0")


def test_reweight_to_a_target_without_strict(h):
    # c is dropped and the rest rescaled to a 0.25, b 0.75 (as the fixed target)
    loose = binstats.reweight(
        h, group="g", ref={"a": 0.2, "b": 0.6, "c": 0.2}, along="date", strict=False
    )
    assert np.allclose(_by_date(loose).loc["t0"], [5.0, 15.0])
    # b has no target: its rows are dropped and a carries each date's total
    only_a = binstats.reweight(h, group="g", ref={"a": 0.5}, along="date", strict=False)
    assert set(only_a["g"]) == {"a"}
    assert only_a.groupby("date")["count"].sum().tolist() == [20.0, 20.0]


def test_reweight_to_a_target_on_an_interval_axis(h):
    # x is the bin axis: [0, 1) holds a, [1, 2) holds b
    target = pd.DataFrame(
        {"x_lo": [0.0, 1.0], "x_hi": [1.0, 2.0], "share": [0.25, 0.75]}
    )
    out = binstats.reweight(h, group="x", ref=target, along="date")
    assert np.allclose(_by_date(out).loc["t0"], [5.0, 15.0])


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
    assert _axes.axes(both.columns)["sample"] == ["sample"]
    with pytest.raises(ValueError, match="other columns"):
        binstats.concat({"x": h, "y": h.drop(columns="g")}, axis="sample")
    with pytest.raises(ValueError, match="already have"):
        binstats.concat({"x": h}, axis="g")
    new = binstats.concat({"x": pl.from_pandas(h)}, axis="sample")
    assert new.columns[0] == "sample"
