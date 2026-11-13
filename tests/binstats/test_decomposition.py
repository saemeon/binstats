"""histogram: growth contributions and the mean, variance and Shapley decompositions."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

import binstats
from binstats import (
    decompose_growth,
    decompose_mean,
    decompose_variance,
)

T0, T1 = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")
YEAR = pd.DateOffset(months=12)


def _cells(date, size, n, mean):
    """One histogram cell: ``n`` units with mean growth ``mean``."""
    return {"date": date, "size": size, "count": n, "sum_yoy": n * mean}


@pytest.fixture
def example():
    # the worked example: Small 0.6 -> 0.5 share, 1.0% -> 1.2%; Large 0.4 -> 0.5, 2.0%
    return pd.DataFrame(
        [
            _cells(T0, "Small", 60, 0.010),
            _cells(T0, "Large", 40, 0.020),
            _cells(T1, "Small", 50, 0.012),
            _cells(T1, "Large", 50, 0.020),
        ]
    )


def test_mean_decomposition_worked_example(example):
    out = decompose_mean(example, "yoy", along="date", ref=YEAR, group="size")
    assert out["date"].unique().tolist() == [T1]
    assert out["difference"].sum() == pytest.approx(0.002)
    assert out["structure"].sum() == pytest.approx(0.0011)
    assert out["composition"].sum() == pytest.approx(0.0009)
    large = out.set_index("size").loc["Large"]
    assert large["structure"] == pytest.approx(0.0)  # its mean did not change


def _random_histogram(seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=24, freq="MS")
    rows = [
        _cells(d, s, int(rng.integers(1, 100)), rng.normal(0.02, 0.01))
        for d in dates
        for s in ["Micro", "Small", "Medium", "Large"]
        if rng.random() > 0.1  # some groups missing in some months
    ]
    return pd.DataFrame(rows)


def test_mean_decomposition_adds_up_exactly():
    h = _random_histogram()
    out = decompose_mean(h, "yoy", along="date", ref=YEAR, group="size")
    mean = h.groupby("date")["sum_yoy"].sum() / h.groupby("date")["count"].sum()
    got = out.groupby("date")["difference"].sum()
    expected = (mean - mean.shift(12)).dropna()
    assert np.allclose(got.to_numpy(), expected.loc[got.index].to_numpy(), atol=1e-15)
    # the per-group structure part is the classic symmetric one; the composition
    # parts are centred, their sum is Kitagawa's sum of mean_avg * change of share
    classic = (out["share"] - out["share_ref"]) * (out["mean"] + out["mean_ref"]) / 2
    assert np.allclose(
        out.groupby("date")["composition"].sum(), classic.groupby(out["date"]).sum()
    )


def test_a_group_on_one_side_adds_only_composition(example):
    entry = pd.concat([example, pd.DataFrame([_cells(T1, "Micro", 10, 0.05)])])
    out = decompose_mean(entry, "yoy", along="date", ref=YEAR, group="size")
    micro = out.set_index("size").loc["Micro"]
    assert micro["share_ref"] == 0
    assert micro["structure"] == 0
    assert micro["composition"] != 0
    mean = entry.groupby("date")["sum_yoy"].sum() / entry.groupby("date")["count"].sum()
    assert out["difference"].sum() == pytest.approx(mean[T1] - mean[T0])


def test_a_missing_month_has_no_result():
    h = _random_histogram()
    gap = h[h["date"] != pd.Timestamp("2023-06-01")]
    out = decompose_mean(gap, "yoy", along="date", ref=YEAR, group="size")
    assert pd.Timestamp("2024-06-01") not in set(out["date"])  # not paired with 2023-05
    assert pd.Timestamp("2024-07-01") in set(out["date"])


def test_compare_with_a_fixed_level():
    h = _random_histogram()
    h["band"] = np.where(h["count"] > 50, "high", "low")
    out = decompose_mean(h, "yoy", along="size", ref="Small", group="band", by="date")
    assert set(out["size"]) == {"Micro", "Medium", "Large"}  # Small is the reference
    with pytest.raises(ValueError, match="not in the data"):
        decompose_mean(h, "yoy", along="size", ref="Huge", group="band", by="date")


def test_contributions_add_up_to_growth():
    h = _random_histogram()
    out = decompose_growth(h, "count", along="date", ref=YEAR, group="size")
    total = h.groupby("date")["count"].sum()
    growth = (total / total.shift(12) - 1).dropna()
    got = out.groupby("date")["contribution"].sum()
    assert np.allclose(got.to_numpy(), growth.loc[got.index].to_numpy())


def test_contributions_of_a_paired_panel():
    # a matched panel: each date holds the units' counts now and 12 months ago
    panel = pd.DataFrame(
        {
            "date": [T1, T1],
            "size": ["Small", "Large"],
            "total": [110.0, 45.0],
            "total_lag": [100.0, 50.0],
        }
    )
    paired = binstats.concat(
        {
            "start": panel[["date", "size", "total_lag"]].rename(
                columns={"total_lag": "count"}
            ),
            "end": panel[["date", "size", "total"]].rename(columns={"total": "count"}),
        },
        axis="side",
    )
    out = decompose_growth(
        paired, "count", along="side", ref="start", group="size", by="date"
    )
    assert out["side"].unique().tolist() == ["end"]
    assert out["contribution"].sum() == pytest.approx(155 / 150 - 1)
    small = out.set_index("size").loc["Small", "contribution"]
    assert small == pytest.approx(10 / 150)


def test_bins_that_differ_between_the_sides_raise():
    fine = [(0.0, 500.0), (500.0, 1000.0)]
    coarse = [(0.0, 1000.0)]
    rows = [
        {"date": d, "amount_lo": lo, "amount_hi": hi, "count": 5, "sum_yoy": 0.1}
        for d, bins in ((T0, fine), (T1, coarse))
        for lo, hi in bins
    ]
    with pytest.raises(ValueError, match="rebin both"):
        decompose_mean(pd.DataFrame(rows), "yoy", along="date", ref=YEAR, group="amount")


@pytest.mark.parametrize("engine", ["polars", "polars_lazy"])
def test_any_engine(engine):
    h = _random_histogram()
    native = pl.from_pandas(h) if engine == "polars" else pl.from_pandas(h).lazy()
    new = decompose_mean(native, "yoy", along="date", ref=YEAR, group="size")
    # the result stays in the input's library and mode
    assert type(new) is type(native)
    new = new.to_pandas() if engine == "polars" else new.collect().to_pandas()
    old = decompose_mean(h, "yoy", along="date", ref=YEAR, group="size")
    new["date"] = (
        pd.to_datetime(new["date"]).dt.tz_localize(None).astype(old["date"].dtype)
    )
    pd.testing.assert_frame_equal(new, old, check_dtype=False)


def _by_amount(seed=1):
    rng = np.random.default_rng(seed)
    rows = [
        {
            "date": d,
            "size": s,
            "amount": w,
            "count": int(rng.integers(1, 50)),
            "sum_yoy": float(rng.normal(0.5, 0.2)),
        }
        for d in pd.to_datetime(["2024-01-01", "2025-01-01"])
        for s in ["Small", "Medium", "Large"]
        for w in ["low", "high"]
    ]
    return pd.DataFrame(rows)


def test_reference_on_two_axes():
    # each size class this year vs. the Small units 12 months earlier, per amount group
    h = _by_amount()
    out = decompose_mean(
        h,
        "yoy",
        along=["date", "size"],
        ref={"date": YEAR, "size": "Small"},
        group="amount",
    )
    assert set(zip(out["date"], out["size"], strict=True)) == {
        (T1, "Small"),
        (T1, "Medium"),
        (T1, "Large"),
    }
    assert set(out["date_ref"]) == {T0}
    assert set(out["size_ref"]) == {"Small"}
    # the same as stacking the two sides by hand
    medium = h[(h["date"] == T1) & (h["size"] == "Medium")].drop(
        columns=["date", "size"]
    )
    small = h[(h["date"] == T0) & (h["size"] == "Small")].drop(columns=["date", "size"])
    by_hand = decompose_mean(
        binstats.concat({"medium": medium, "small": small}, axis="sample"),
        "yoy",
        along="sample",
        ref="small",
        group="amount",
    )
    got = out[out["size"] == "Medium"].set_index("amount")["difference"]
    assert np.allclose(got, by_hand.set_index("amount")["difference"].loc[got.index])
    with pytest.raises(ValueError, match="maps each axis"):
        decompose_mean(h, "yoy", along=["date", "size"], ref=YEAR, group="amount")


def test_how_keeps_cells_as_in_a_join(example):
    entry = pd.concat([example, pd.DataFrame([_cells(T1, "Micro", 10, 0.05)])])
    outer = decompose_growth(entry, "count", along="date", ref=YEAR, group="size")
    inner = decompose_growth(
        entry, "count", along="date", ref=YEAR, group="size", how="inner"
    )
    assert "Micro" in set(outer["size"])
    assert "Micro" not in set(inner["size"])  # on one side only


def test_a_one_sided_cell_has_no_min_on_the_other_side(example):
    h = pd.concat([example, pd.DataFrame([_cells(T1, "Micro", 10, 0.05)])])
    h["max_yoy"] = h["sum_yoy"] / h["count"] + 0.01
    from binstats.comparison import _sides  # noqa: PLC0415

    w = _sides(h, "date", YEAR, ["size"], ["count", "max_yoy"]).set_index("size")
    assert w.loc["Micro", "count_ref"] == 0
    assert np.isnan(w.loc["Micro", "max_yoy_ref"])


def _means(h, by):
    s = h.groupby(by)[["sum_yoy", "count"]].sum()
    return s["sum_yoy"] / s["count"]


@pytest.mark.parametrize("ref", ["pooled", "others"])
def test_each_group_against_the_pooled_total(ref):
    h = _by_amount()
    out = decompose_mean(h, "yoy", along="size", ref=ref, group="amount", by="date")
    got = out.groupby(["date", "size"])["difference"].sum()
    for (date, size), diff in got.items():
        one = h[h["date"] == date]
        rest = one if ref == "pooled" else one[one["size"] != size]
        mine = one[one["size"] == size]
        expected = _means(mine, "date").iloc[0] - _means(rest, "date").iloc[0]
        assert diff == pytest.approx(expected, abs=1e-15)
    assert set(out["size_ref"]) == {ref}


def test_a_level_named_like_the_pooled_reference_raises():
    h = _by_amount().replace({"size": {"Small": "pooled"}})
    with pytest.raises(ValueError, match="level named"):
        decompose_mean(h, "yoy", along="size", ref="pooled", group="amount", by="date")


def test_cells_without_a_value_do_not_bias_the_mean(example):
    # rows without a growth bin have a count but no sum: they must not count
    h = example.assign(yoy_lo=0.0, yoy_hi=1.0)
    missing = h.assign(yoy_lo=np.nan, yoy_hi=np.nan, sum_yoy=0.0)
    out = decompose_mean(
        pd.concat([h, missing]), "yoy", along="date", ref=YEAR, group="size"
    )
    assert out["difference"].sum() == pytest.approx(0.002)


def test_variance_decomposition_is_exact():
    rng = np.random.default_rng(11)
    raw = pd.DataFrame(
        {
            "date": rng.choice([T0, T1], 6000),
            "size": rng.choice(["Small", "Medium", "Large"], 6000),
        }
    )
    later = raw["date"] == T1
    spread = np.where(raw["size"] == "Large", 0.03, 0.01) * (1 + 0.5 * later)
    raw["yoy"] = rng.normal(np.where(raw["size"] == "Large", 0.02, 0.0), spread)
    raw["yoy_sq"] = raw["yoy"] ** 2
    h = binstats.histogram(
        raw, {"date": None, "size": None}, ["count", "sum_yoy", "sum_yoy_sq"]
    )
    out = decompose_variance(h, "yoy", along="date", ref=YEAR, group="size")
    var = raw.groupby("date")["yoy"].var(ddof=0)
    assert out["difference"].sum() == pytest.approx(var[T1] - var[T0], abs=1e-15)
    assert out["within_structure"].sum() > 0  # every group spread out


def test_since_chains_the_links_to_the_growth_since_the_base():
    rng = np.random.default_rng(12)
    dates = pd.date_range("2020-01-01", periods=61, freq="MS")
    rows = [
        {"date": d, "size": s, "count": int(rng.integers(50, 150))}
        for d in dates
        for s in ["Small", "Medium", "Large"]
    ]
    h = pd.DataFrame(rows)
    yoy = decompose_growth(h, "count", along="date", ref=YEAR, group="size")
    base = pd.Timestamp("2020-01-01")
    out = decompose_growth(h, "count", along="date", ref=YEAR, group="size", since=base)
    assert set(out["date_ref"]) == {base}
    total = h.groupby("date")["count"].sum()
    for end, part in out.groupby("date"):
        assert part["contribution"].sum() == pytest.approx(total[end] / total[base] - 1)
    assert sorted(out["date"].unique()) == [base + YEAR * k for k in range(1, 6)]
    # adding the yearly contributions would not give the growth since the base
    naive = yoy[yoy["date"].isin(out["date"])].groupby("size")["contribution"].sum()
    chained = out[out["date"] == out["date"].max()].set_index("size")["contribution"]
    assert not np.allclose(naive.loc[chained.index], chained)


def test_shapley_over_two_groupings():
    from binstats import decompose_mean_shapley  # noqa: PLC0415

    rng = np.random.default_rng(13)
    rows = [
        {
            "date": d,
            "size": s,
            "amount": w,
            "count": int(rng.integers(10, 200)),
            "sum_yoy": float(rng.normal(1.0, 0.5)),
        }
        for d in (T0, T1)
        for s in ["Small", "Medium", "Large"]
        for w in ["low", "mid", "high"]
        if not (d == T1 and s == "Large" and w == "low")  # a cell on one side only
    ]
    h = pd.DataFrame(rows)
    out = decompose_mean_shapley(
        h, "yoy", along="date", ref=YEAR, groups=["size", "amount"]
    )
    assert list(out.columns) == [
        "date",
        "date_ref",
        "composition_size",
        "composition_amount",
        "structure",
        "difference",
    ]
    mean = _means(h, "date")
    assert out["difference"].item() == pytest.approx(mean[T1] - mean[T0], abs=1e-15)
    # one grouping: the Shapley composition is the mean decomposition's total
    one = decompose_mean_shapley(h, "yoy", along="date", ref=YEAR, groups=["size"])
    split = decompose_mean(h, "yoy", along="date", ref=YEAR, group="size")
    assert one["composition_size"].item() == pytest.approx(split["composition"].sum())
    assert one["structure"].item() == pytest.approx(split["structure"].sum())


def test_since_needs_a_time_axis_and_an_offset():
    h = _random_histogram()
    with pytest.raises(ValueError, match="since chains"):
        decompose_growth(h, "count", along="size", ref="Small", group="date", since=T0)
