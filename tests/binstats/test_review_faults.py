"""Regression tests of faults found in the review of 2026-12-29; expected values by hand."""

import datetime

import numpy as np
import pandas as pd
import polars as pl
import pytest

import binstats

ENGINES = {"pandas": lambda d: d, "polars": pl.from_pandas}


@pytest.fixture(params=ENGINES)
def engine(request):
    return ENGINES[request.param]


def _hist(rows, names):
    frame = pd.DataFrame(rows, columns=[*names, "x_lo", "x_hi", "count"])
    return frame.astype({"x_lo": float, "x_hi": float, "count": float})


def _records(frame):
    return frame.to_dicts() if isinstance(frame, pl.DataFrame) else frame.to_dict("records")  # fmt: skip


#: Two groups, medians 12 and 7.5 (8 and 6 units).
TWO = [("a", 0, 10, 3), ("a", 10, 20, 5), ("b", 0, 10, 4), ("b", 10, 20, 2)]


def test_a_histogram_given_by_keyword_does_not_overflow():
    h = pl.DataFrame(
        {"x_lo": [0.0, 1.0], "x_hi": [1.0, 2.0], "count": [2_000_000_000] * 2},
        schema_overrides={"count": pl.Int32},
    )
    assert binstats.total(axis="x", h=h)["total"].item() == 4_000_000_000


@pytest.mark.parametrize("step", [10, 5, 1])
def test_polarization_does_not_depend_on_the_width_of_even_bins(step):
    # reference even on [0, 20), level even on [0, 10): moved to the reference's median,
    # its ranks are even on [.25, .75], E|r - 1/2| = 1/8, mrp = 4/8 - 1
    lows = range(0, 20, step)
    rows = [("ref", lo, lo + step, step) for lo in lows]
    rows += [("level", lo, lo + step, step if lo < 10 else 0) for lo in lows]
    out = binstats.polarization(_hist(rows, ["g"]), "x", along="g", ref="ref")
    assert out[["mrp", "lrp", "urp"]].to_numpy() == pytest.approx(-0.5)


def test_polarization_counts_weight_outside_the_references_range():
    # reference even on [5, 15), level even on [0, 20): half the ranks are 0 or 1, the
    # others even on [0, 1]; E|r - 1/2| = .5 * .5 + .5 * .25 = 3/8, mrp = 12/8 - 1
    rows = [("ref", i, i + 1, 2 if 5 <= i < 15 else 0) for i in range(20)]
    rows += [("level", i, i + 1, 1) for i in range(20)]
    out = binstats.polarization(_hist(rows, ["g"]), "x", along="g", ref="ref")
    assert out[["mrp", "lrp", "urp"]].to_numpy() == pytest.approx(0.5)


def test_the_shapley_split_names_its_quantile_levels():
    rows = [(g, r, lo, lo + 10, c) for (g, lo, c) in [("a", 0, 1), ("a", 10, 3), ("b", 0, 3), ("b", 10, 1)] for r in "pq"]  # fmt: skip
    h = _hist(rows, ["g", "r"])
    options = {"along": "g", "ref": "a", "groups": "r"}
    out = binstats.decompose_quantile_shapley(h, "x", [0.25, 0.5], **options)
    assert out["q"].tolist() == [0.25, 0.5]
    # a: quantiles 10 and 13.33; b: 3.33 and 6.67
    assert out["difference"].to_numpy() == pytest.approx([-20 / 3, -20 / 3])


def test_a_missing_group_keeps_its_points(engine):
    rows = [(None if g == "b" else g, *rest) for g, *rest in TWO]
    h = engine(_hist(rows, ["g"]))
    points = binstats.quantile(h, "x", 0.5, by="g", name="x")
    below = binstats.cdf(h, "x", points, by="g")
    assert sorted(r["cdf"] for r in _records(below)) == pytest.approx([3, 4])
    above = binstats.share_above(h, "x", points, by="g")
    assert [r["share_above"] for r in _records(above)] == pytest.approx([0.5, 0.5])


def test_a_group_without_weight_has_missing_shares_not_nan():
    rows = [(g, lo, hi, 0 if g == "b" else c) for g, lo, hi, c in TWO]
    h = pl.from_pandas(_hist(rows, ["g"]))
    shares = binstats.normalize(h, by="g")
    assert shares["share"].null_count() == 2 and not shares["share"].is_nan().any()
    # the other group's median is untouched: 3 + 5 units, the middle at 10 + 10 * 1/5
    assert binstats.quantile(shares, "x", weight="share")["value"].item() == 12.0


def test_a_group_without_weight_has_no_mode(engine):
    rows = [(g, lo, hi, 0 if g == "b" else c) for g, lo, hi, c in TWO]
    density = binstats.density(engine(_hist(rows, ["g"])), "x", [5.0, 15.0], by="g")
    found = {r["g"]: r["mode"] for r in _records(binstats.mode(density, "x"))}
    assert found["a"] == 15.0 and pd.isna(found["b"])


@pytest.mark.parametrize("plain", [False, True])
@pytest.mark.parametrize(
    "value",
    [
        "2025-02-01",
        ["2025-02-01"],
        slice("2025-01-15", None),
        np.array(["2025-02-01"], dtype="datetime64[ns]"),
        pd.DatetimeIndex(["2025-02-01"]),
    ],
)
def test_filter_takes_dates_as_text_and_arrays(engine, plain, value):
    days = pd.to_datetime(["2025-01-01", "2025-02-01"])
    h = engine(pd.DataFrame({"date": days, "count": [1, 2]}))
    if plain and isinstance(h, pl.DataFrame):
        h = h.with_columns(pl.col("date").cast(pl.Date))
    assert [r["count"] for r in _records(binstats.filter(h, date=value))] == [2]


@pytest.mark.parametrize(
    ("months", "levels"), [(1, 13), (3, 11), (12, 2)], ids=["1", "3", "12"]
)
@pytest.mark.parametrize("plain", [False, True])
def test_month_ends_find_their_reference(months, levels, plain):
    days = list(pd.date_range("2024-01-31", periods=14, freq="ME"))
    if plain:
        days = [d.date() for d in days]
    rows = [(d, lo, lo + 1, 1 + lo) for d in days for lo in (0, 1)]
    out = binstats.distance(
        _hist(rows, ["date"]), "x", along="date", ref=pd.DateOffset(months=months)
    )
    assert len(out) == levels
    apart = [
        (a.year * 12 + a.month) - (b.year * 12 + b.month)
        for a, b in zip(out["date"], out["date_ref"], strict=True)
    ]
    assert set(apart) == {months}


def test_weeks_are_matched_by_day_not_by_month():
    weeks = pd.date_range("2025-01-06", periods=12, freq="7D")
    h = _hist([(d, 0, 1, 1) for d in weeks], ["date"])
    out = binstats.pair(h, along="date", ref=pd.DateOffset(days=28))
    assert len(out) == 8
    # a month back from a Monday is seldom one: no pairs with another day of the month
    out = binstats.pair(h, along="date", ref=pd.DateOffset(months=1))
    assert (out["date"] - pd.DateOffset(months=1) == out["date_ref"]).all()


def test_pair_with_the_pooled_total_needs_no_keys():
    out = binstats.pair(_hist(TWO, ["g"]), along="g", ref="pooled")
    assert out["count"].tolist() == [8, 6] and out["count_ref"].tolist() == [14, 14]


def test_the_others_have_one_name_in_every_comparison():
    h = _hist(TWO, ["g"]).assign(sum_x=1.0)
    options = {"along": "g", "ref": "others"}
    results = [
        binstats.distance(h, "x", **options),
        binstats.divergence(h, "x", **options),
        binstats.polarization(h, "x", **options),
        binstats.pair(h, **options),
    ]
    assert {name for r in results for name in r["g_ref"]} == {"others"}


def test_an_interval_axis_cannot_be_compared_along():
    for compare in (binstats.distance, binstats.polarization, binstats.divergence):
        with pytest.raises(ValueError, match="not the interval axis 'y'"):
            compare(_hist(TWO, ["g"]).assign(y_lo=0.0, y_hi=1.0), "x", along="y", ref=0)


@pytest.mark.parametrize("by", ["g", None])
@pytest.mark.parametrize("name", ["mad", "lmoments", "huber", "trimmed_mean", "mean"])
def test_an_empty_histogram_gives_no_values(name, by):
    out = getattr(binstats, name)(_hist([], ["g"]), "x", by=by)
    assert len(out) == (0 if by else len(out)) and out.isna().all().all()


def test_wrong_options_are_refused():
    h = _hist(TWO, ["g"]).assign(sum_x=1.0)
    with pytest.raises(ValueError, match="below upper"):
        binstats.share_between(h, "x", 10, 0)
    with pytest.raises(ValueError, match="q must lie"):
        binstats.lorenz(h, "x", 1.5)
    with pytest.raises(ValueError, match="level must lie"):
        binstats.half_width(binstats.density(h, "x", [5.0, 15.0]), "x", 2)
    with pytest.raises(TypeError, match="one by one"):
        binstats.project(h, ["g"])
    times = pd.DataFrame({"date": [pd.Timestamp("2025-01-01")], "count": [1]})
    with pytest.raises(ValueError, match="freq must be one of"):
        binstats.rebin(times, "date", freq="W")


def test_export_puts_a_missing_group_last():
    q = pd.DataFrame({"g": [None, "a"], "q": [0.5, 0.5], "value": [1.0, 2.0]})
    assert [v[1][0] for v in binstats.to_arrays(q, "q", by="g").values()] == [2.0, 1.0]


def test_the_boxplot_draws_after_the_documented_renaming():
    plt = pytest.importorskip("matplotlib.pyplot")
    box = binstats.boxplot(_hist(TWO, ["g"]), "x", by="g")
    stats = box.rename(columns={"Q1": "q1", "Q2": "med", "Q3": "q3"})
    figure, ax = plt.subplots()
    drawn = ax.bxp(stats.to_dict("records"), showfliers=False)
    assert [line.get_ydata()[0] for line in drawn["medians"]] == [12.0, 7.5]
    plt.close(figure)


def test_plain_dates_stay_dates():
    days = [datetime.date(2024, 1, 31), datetime.date(2024, 2, 29)]
    h = pl.DataFrame({"date": days, "count": [1, 2]})
    out = binstats.pair(h, along="date", ref=pd.DateOffset(months=1))
    assert str(out["date_ref"][0])[:10] == "2024-01-31"


def test_a_missing_group_keeps_its_parts_of_a_quantile():
    rows = [
        (year, g, k, lo, lo + 10, count)
        for year, counts in ((1, (3, 3)), (2, (6, 4)))
        for g in (None, "a")
        for k in "pq"
        for lo, count in zip((0, 10), counts, strict=True)
    ]
    h = _hist(rows, ["year", "g", "k"])
    out = binstats.decompose_quantile(h, "x", along="year", ref=1, group="k", by="g")
    # each median goes from 10 to 10 * 5/6, half of it from p and half from q
    assert out["difference"].to_numpy() == pytest.approx([-5 / 6] * 4)
