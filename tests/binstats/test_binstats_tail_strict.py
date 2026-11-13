"""tail="edge" in the measures, and the strict select."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

import binstats


@pytest.fixture
def h():
    # 70% of the weight in the open upper bin
    return pd.DataFrame(
        {
            "x_lo": [-np.inf, 0.0, 1.0, 2.0],
            "x_hi": [0.0, 1.0, 2.0, np.inf],
            "count": [10, 10, 10, 70],
        }
    )


def test_trimmed_mean_with_the_open_bin_on_its_edge(h):
    assert np.isnan(binstats.trimmed_mean(h, "x", 0.1)["trimmed_mean"].item())
    # Q(u): 0 below 0.1, linear over [0, 1) and [1, 2), then 2 from u = 0.3
    out = binstats.trimmed_mean(h, "x", 0.1, tail="edge")["trimmed_mean"].item()
    assert out == pytest.approx((0.05 + 0.15 + 1.2) / 0.8)


def test_fenced_mean_with_the_open_bin_on_its_edge(h):
    assert binstats.mean(h, "x", k=1.5)["mean"].isna().all()
    # quartiles 1.5 and 2, fences 0.75 and 2.75: the bins at 1.5 and 2 count
    out = binstats.mean(h, "x", k=1.5, tail="edge")["mean"].item()
    assert out == pytest.approx((10 * 1.5 + 70 * 2) / 80)
    # without fences: unknown with weight in an open bin, unless closed at its edge
    assert binstats.mean(h, "x")["mean"].isna().all()
    edge = binstats.mean(h, "x", tail="edge")["mean"].item()
    assert edge == pytest.approx((10 * 0 + 10 * 0.5 + 10 * 1.5 + 70 * 2) / 100)


def test_mad_lmoments_and_huber_take_tail(h):
    assert np.isnan(binstats.mad(h, "x")["mad"].item())
    assert np.isfinite(binstats.mad(h, "x", tail="edge")["mad"].item())
    assert binstats.lmoments(h, "x")["l1"].isna().all()
    l1 = binstats.lmoments(h, "x", tail="edge")["l1"].item()
    assert l1 == pytest.approx(binstats.mean(h, "x", tail="edge")["mean"].item())
    assert np.isfinite(binstats.huber(h, "x", tail="edge")["huber"].item())
    with pytest.raises(ValueError, match="tail must be"):
        binstats.mean(h, "x", tail="pareto")


def test_quantile_order_with_a_collapsed_lower_bin():
    # the lower open bin collapses onto 0, the left edge of the next bin
    h = pd.DataFrame({"x_lo": [-np.inf, 0.0], "x_hi": [0.0, 1.0], "count": [50, 50]})
    out = binstats.trimmed_mean(h, "x", 0.0, tail="edge")["trimmed_mean"].item()
    assert out == pytest.approx(0.25)


def test_filter_raises_on_a_bound_inside_a_bin():
    h = pd.DataFrame({"x_lo": [0.0, 0.01], "x_hi": [0.01, 0.02], "count": [3, 4]})
    with pytest.raises(ValueError, match="lies inside 1 bin"):
        binstats.filter(h, x=slice(0.005, None))
    loose = binstats.filter(h, x=slice(0.005, None), strict=False)
    assert loose["count"].tolist() == [4]
    assert binstats.filter(h, x=slice(0.01, None))["count"].tolist() == [4]
    lazy = pl.from_pandas(h).lazy()
    with pytest.raises(ValueError, match="lies inside"):
        binstats.remove(lazy, x=slice(None, 0.015))
    # a bin with no weight does not count
    empty = h.assign(count=[3, 0])
    assert len(binstats.filter(empty, x=slice(None, 0.015))) == 1


def test_count_of_a_value_ignores_missing_values():
    panel = pd.DataFrame({"g": ["a"] * 4, "v": [1.0, 3.0, np.nan, np.nan]})
    plain = binstats.histogram(panel, {"g": None}, ["count", "sum_v"])
    valid = binstats.histogram(panel, {"g": None}, ["count", "count_v", "sum_v"])
    assert valid["count_v"].tolist() == [2]
    assert binstats.average(plain, "v")["average"].item() == pytest.approx(1.0)
    assert binstats.average(valid, "v")["average"].item() == pytest.approx(2.0)
    lazy = binstats.histogram(pl.from_pandas(panel).lazy(), {"g": None}, ["count_v"])
    assert lazy.collect()["count_v"].to_list() == [2]


def test_project_refuses_a_text_column_named_like_a_measure():
    h = pd.DataFrame(
        {
            "share_class": ["A", "B"],
            "x_lo": [0.0, 1.0],
            "x_hi": [1.0, 2.0],
            "count": [1, 2],
        }
    )
    with pytest.raises(ValueError, match="not numeric"):
        binstats.project(h, "x")


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_a_null_group_is_a_group(engine):
    h = pd.DataFrame(
        {
            "g": ["a", "a", None, None],
            "x_lo": [0.0, 1.0, 0.0, 1.0],
            "x_hi": [1.0, 2.0, 1.0, 2.0],
            "count": [1, 3, 2, 2],
        }
    )
    native = {"pandas": h, "polars": pl.from_pandas(h)}[engine]

    def frame(out):
        return out.to_pandas() if engine == "polars" else out

    shares = frame(binstats.normalize(native, by="g", sort=True))
    assert shares["share"].notna().all()
    assert shares.loc[shares["g"].isna(), "share"].sum() == pytest.approx(1.0)
    box = frame(binstats.boxplot(native, "x", by="g"))
    assert box.loc[box["g"].isna(), "whishi"].notna().all()


def test_open_bins_close_only_on_request():
    # an open top bin with a known mean and a stored maximum
    h = pd.DataFrame(
        {
            "x_lo": [0.0, 1000.0],
            "x_hi": [1000.0, np.inf],
            "count": [90, 10],
            "sum_x": [45_000.0, 30_000.0],
            "max_x": [1000.0, 9000.0],
        }
    )
    assert np.isnan(binstats.quantile(h, "x", 0.99)["value"].item())  # open
    closed = binstats.quantile(h, "x", 0.99, tail="minmax")["value"].item()
    pareto = binstats.quantile(h, "x", 0.99, tail="pareto")["value"].item()
    assert closed == pytest.approx(1000 + 0.9 * 8000)
    assert pareto != pytest.approx(closed)  # pareto is applied, not overridden
    with pytest.raises(KeyError, match="needs the measure"):
        binstats.quantile(h.drop(columns="max_x"), "x", 0.99, tail="minmax")


@pytest.mark.parametrize(
    "call",
    [
        lambda f: binstats.mean(f, "yoy", by=["date", "size"]),
        lambda f: binstats.mean(f, "yoy", by=["date", "size"], k=1.5),
        lambda f: binstats.whiskers(f, "yoy", by=["date", "size"]),
        lambda f: binstats.boxplot(f, "yoy", by=["date", "size"]),
        lambda f: binstats.huber(f, "yoy", by=["date", "size"]),
    ],
)
def test_unknown_representatives_agree_on_every_engine(call):
    path = Path(__file__).parent / "data" / "histogram_stats" / "histogram.csv"
    h = pd.read_csv(path, parse_dates=["date"], float_precision="round_trip")
    expected = call(h)
    assert expected.isna().any().any()  # the open bins leave some values unknown
    lazy = call(pl.from_pandas(h).lazy()).collect().to_pandas()
    pd.testing.assert_frame_equal(expected, lazy, check_dtype=False, rtol=1e-12)
