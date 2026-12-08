import inspect

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest
from pyspark.ml.feature import Bucketizer

import binstats
from binstats import edges, labels

GRID = (-np.inf, -0.1, -0.02, -0.005, 0.0, 0.005, 0.01, 0.02, 0.05, 0.1, np.inf)
COARSE = (-np.inf, -0.02, 0.0, 0.02, np.inf)
ENGINES = ["pandas", "polars", "spark"]
BY = ["date", "size"]


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(0)
    n = 5000
    yoy = rng.normal(0.015, 0.03, n)
    yoy[rng.random(n) < 0.01] = np.nan
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                rng.choice(["2024-01-01", "2024-02-01", "2025-03-01"], n)
            ),
            "size": rng.choice(["Small", "Large"], n),
            "yoy": yoy,
        }
    )


@pytest.fixture(scope="module")
def h(panel):
    return binstats.histogram(panel, {"date": None, "size": None, "yoy": GRID})


def _native(frame, engine, spark):
    if engine == "pandas":
        return frame
    if engine == "polars":
        return pl.from_pandas(frame)
    return spark.createDataFrame(frame)


def _pandas(native):
    out = nw.from_native(native)
    out = out.collect() if isinstance(out, nw.LazyFrame) else out
    return out.to_pandas()


def _same(a, b, keys):
    a = a.sort_values(keys).reset_index(drop=True)
    b = b.sort_values(keys).reset_index(drop=True)[a.columns]
    a.columns.name = b.columns.name = None
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_axes_and_measures(h):
    assert binstats.axes(h.columns) == {
        "date": ["date"],
        "size": ["size"],
        "yoy": ["yoy_lo", "yoy_hi"],
    }
    assert binstats.measures(h.columns) == ["count"]


def test_labels_and_edges_as_bins():
    assert labels(GRID)[:2] == ["[-inf, -0.1)", "[-0.1, -0.02)"]
    with pytest.raises(ValueError, match="strictly increasing"):
        edges([0.0, 0.0, 1.0])


def test_binstats_matches_a_plain_spark_count(spark, panel, h):
    sdf = spark.createDataFrame(panel)
    counted = (
        Bucketizer(splits=list(GRID), inputCol="yoy", outputCol="yoy_group")
        .setHandleInvalid("keep")
        .transform(sdf)
        .groupBy("date", "size", "yoy_group")
        .count()
        .toPandas()
    )
    # the bucket index to its edges; Bucketizer's "keep" bucket has none
    i = counted["yoy_group"].fillna(len(GRID) - 1).astype(int).to_numpy()
    valid = i < len(GRID) - 1
    g = np.asarray(GRID)
    today = pd.DataFrame(
        {
            "date": counted["date"].dt.tz_localize(None),
            "size": counted["size"],
            "yoy_lo": np.where(valid, g[np.minimum(i, len(g) - 2)], np.nan),
            "yoy_hi": np.where(valid, g[np.minimum(i + 1, len(g) - 1)], np.nan),
            "count": counted["count"],
        }
    )
    new = binstats.histogram(sdf, {"date": None, "size": None, "yoy": GRID}).toPandas()
    keys = ["date", "size", "yoy_lo"]
    _same(new, today, keys)
    _same(h, today, keys)  # pandas and Spark agree
    assert h["count"].sum() == len(panel)  # nothing lost: missing growth has null edges


def test_sum_measures(panel):
    squared = panel.assign(yoy_sq=panel["yoy"] ** 2)
    h = binstats.histogram(
        squared, {"size": None}, ["count", "sum_yoy", "sum_yoy_sq"], sort=True
    )
    g = panel.groupby("size")["yoy"]
    assert np.allclose(h["sum_yoy"], g.sum().to_numpy())
    assert np.allclose(
        h["sum_yoy_sq"], (panel["yoy"] ** 2).groupby(panel["size"]).sum()
    )


@pytest.mark.parametrize("engine", ENGINES)
def test_project_matches_a_groupby(spark, engine, h):
    new = _pandas(binstats.project(_native(h, engine, spark), "date", "yoy"))
    keys = ["date", "yoy_lo", "yoy_hi"]
    today = h.groupby(keys, dropna=False)["count"].sum().reset_index()
    _same(new, today, ["date", "yoy_lo"])


@pytest.mark.parametrize("engine", ENGINES)
def test_rebin_interval_matches_relabelling_by_hand(spark, engine, h):
    new = _pandas(binstats.rebin(_native(h, engine, spark), "yoy", COARSE))
    e = np.asarray(COARSE)
    inside = h.dropna(subset=["yoy_lo"])
    i = np.searchsorted(e, inside["yoy_lo"], side="right") - 1
    today = (
        inside.assign(yoy_lo=e[i], yoy_hi=e[i + 1])
        .groupby(["date", "size", "yoy_lo", "yoy_hi"], as_index=False)["count"]
        .sum()
    )
    _same(new.dropna(), today, ["date", "size", "yoy_lo"])


@pytest.mark.parametrize("engine", ENGINES)
def test_rebin_time_to_years(spark, engine, h):
    new = _pandas(binstats.rebin(_native(h, engine, spark), "date", freq="Y"))
    assert sorted(pd.to_datetime(new["date"]).dt.year.unique()) == [2024, 2025]
    assert new["count"].sum() == h["count"].sum()


def test_rebin_refuses_edges_that_split_a_bin(h):
    with pytest.raises(ValueError, match="reach across"):
        binstats.rebin(h, "yoy", (-np.inf, 0.015, np.inf))


@pytest.mark.parametrize("engine", ENGINES)
def test_quantile_is_the_same_on_every_engine(spark, engine, h):
    # pandas is the reference; its values are checked against scipy in
    # test_binstats_reference.py
    q = [0.1, 0.5, 0.9]
    by = ["date", "size"]
    new = _pandas(binstats.quantile(_native(h, engine, spark), "yoy", q, by=by))
    _same(new, binstats.quantile(h, "yoy", q, by=by), [*by, "q"])


def test_quantile_in_an_open_bin_is_null():
    h = pd.DataFrame({"x_lo": [0.0, 1.0], "x_hi": [1.0, np.inf], "count": [1, 9]})
    out = binstats.quantile(h, "x", [0.05, 0.5])
    assert out["value"].iloc[0] == pytest.approx(0.5)
    assert pd.isna(out["value"].iloc[1])


def test_rebin_onto_an_edge_without_data():
    # no cell starts at 2, yet [0, 2) and [2, 4) are a valid coarsening
    h = pd.DataFrame(
        {"x_lo": [0.0, 1.0, 3.0], "x_hi": [1.0, 2.0, 4.0], "count": [1, 2, 4]}
    )
    out = binstats.rebin(h, "x", (0.0, 2.0, 4.0))
    assert out["count"].tolist() == [3, 4]


def test_rebin_onto_many_edges_and_refuses_values_below():
    fine = np.round(np.arange(-1, 1.0001, 0.001), 6)
    h = pd.DataFrame({"x_lo": fine[:-1], "x_hi": fine[1:], "count": 1})
    coarse = np.round(np.arange(-1, 1.0001, 0.004), 6)
    out = binstats.rebin(h, "x", coarse)
    assert len(out) == len(coarse) - 1 and (out["count"] == 4).all()
    with pytest.raises(ValueError, match="reach across"):
        binstats.rebin(h, "x", coarse[1:])  # the first fine bins lie below


# a grid with a one-float bin [b, nextafter(b)): two edges equal to 9 decimals
_B = -0.1
_B_NEXT = float(np.nextafter(_B, np.inf))
_PAIRED = (-np.inf, -0.2, _B, _B_NEXT, 0.0, np.inf)
_PAIRED_COUNTS = [1, 10, 100, 1000, 10000]


@pytest.mark.parametrize("seed", range(8))
def test_rebin_with_paired_edges_is_exact_in_any_row_order(seed):
    rows = pd.DataFrame(
        {"x_lo": _PAIRED[:-1], "x_hi": _PAIRED[1:], "count": _PAIRED_COUNTS}
    )
    h = rows.sample(frac=1, random_state=seed, ignore_index=True)
    # the one-float bin starts at -0.1: it belongs to [-0.1, 0)
    out = binstats.rebin(h, "x", (-np.inf, _B, 0.0, np.inf), sort=True)
    assert out["count"].tolist() == [11, 1100, 10000]
    assert out["x_lo"].tolist() == [-np.inf, _B, 0.0]
    # both edges of the pair, given exactly, keep the one-float bin apart
    out = binstats.rebin(h, "x", (-np.inf, _B, _B_NEXT, np.inf), sort=True)
    assert out["count"].tolist() == [11, 100, 11000]


def test_rebin_refuses_an_edge_close_to_two_edges():
    h = pd.DataFrame(
        {"x_lo": _PAIRED[:-1], "x_hi": _PAIRED[1:], "count": _PAIRED_COUNTS}
    )
    # neither edge of the pair exactly, and equal to both to 9 decimals
    with pytest.raises(ValueError, match="ambiguous"):
        binstats.rebin(h, "x", (-np.inf, _B + 1e-13, np.inf))


def test_binstats_on_polars_matches_pandas(panel, h):
    new = binstats.histogram(
        pl.from_pandas(panel), {"date": None, "size": None, "yoy": GRID}
    )
    assert new.schema["count"] == pl.Int64
    _same(_pandas(new), h, ["date", "size", "yoy_lo"])


STATISTICS = {
    "total": lambda h: binstats.total(h, "yoy", by=BY),
    "mass": lambda h: binstats.mass(h, "yoy", COARSE, by=BY),
    "mass_interpolated": lambda h: binstats.mass(
        h, "yoy", [-np.inf, -0.03, 0.001, np.inf], by=BY, interpolate=True
    ),
    "density": lambda h: binstats.density(
        h, "yoy", np.linspace(-0.08, 0.08, 17), by=BY
    ),
    "density_smooth": lambda h: binstats.density(
        h, "yoy", np.linspace(-0.08, 0.08, 17), by=BY, smooth=0.02
    ),
    "boxplot": lambda h: binstats.boxplot(h, "yoy", by=BY),
    "whiskers": lambda h: binstats.whiskers(h, "yoy", by=BY, k=1.0),
    "mean": lambda h: binstats.mean(h, "yoy", by=BY),
    "mean_fenced": lambda h: binstats.mean(h, "yoy", by=BY, k=1.5),
    "median": lambda h: binstats.quantile(h, "yoy", by="date"),
}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", STATISTICS)
def test_statistics_are_the_same_on_every_engine(spark, engine, name, h):
    stat = STATISTICS[name]
    expected = stat(h)
    keys = [c for c in expected.columns if c in [*BY, "bin", "yoy"]]
    _same(_pandas(stat(_native(h, engine, spark))), expected, keys)


@pytest.mark.parametrize("engine", ENGINES)
def test_unresolved_is_the_same_on_every_engine(spark, engine, h):
    cuts = [-np.inf, -0.03, 0.0, 0.001, np.inf]
    assert binstats.unresolved(_native(h, engine, spark), "yoy", cuts) == [
        -0.03,
        0.001,
    ]


def test_by_sums_out_the_other_axes_first(h):
    by_date = binstats.quantile(h, "yoy", [0.25, 0.5], by="date")
    projected = binstats.quantile(
        binstats.project(h, "date", "yoy"), "yoy", [0.25, 0.5], by="date"
    )
    _same(by_date, projected, ["date", "q"])
    overall = binstats.total(h, "yoy")
    assert overall.columns.tolist() == ["total"]
    assert overall["total"].item() == h.dropna(subset=["yoy_lo"])["count"].sum()


def test_by_takes_axis_names_or_single_columns():
    h = pd.DataFrame(
        {
            "amount_lo": [0.0, 0.0, 1.0],
            "amount_hi": [1.0, 1.0, 2.0],
            "x_lo": [0.0, 1.0, 0.0],
            "x_hi": [1.0, 2.0, 1.0],
            "count": [1, 1, 2],
        }
    )
    by_axis = binstats.total(h, "x", by="amount")
    assert by_axis.columns.tolist() == ["amount_lo", "amount_hi", "total"]
    by_edge = binstats.quantile(h, "x", by="amount_lo")
    assert by_edge.columns.tolist() == ["amount_lo", "value"]  # a scalar q: no q column
    assert by_edge["value"].tolist() == [1.0, 0.5]
    with pytest.raises(ValueError, match="axis"):
        binstats.total(h, "x", by="x")
    with pytest.raises(KeyError, match="no axis"):
        binstats.total(h, "x", by="size")


def test_boxplot_is_made_of_its_parts(h):
    # open bins closed at their edges: every mean is known
    box = binstats.boxplot(h, "yoy", by=BY, tail="edge")
    q = binstats.quantile(h, "yoy", [0.25, 0.5, 0.75], by=BY, tail="edge")
    assert np.allclose(box["Q2"], q[q["q"] == 0.5]["value"], equal_nan=True)
    whiskers = binstats.whiskers(h, "yoy", by=BY, tail="edge")
    assert np.allclose(box["whislo"], whiskers["whislo"], equal_nan=True)
    fenced = binstats.mean(h, "yoy", by=BY, k=1.5, tail="edge")["mean"]
    assert np.allclose(box["mean"], fenced.fillna(box["Q2"]), equal_nan=True)
    # left open: unknown where an open bin with weight may lie inside a fence
    open_ = binstats.boxplot(h, "yoy", by=BY)
    unknown = binstats.mean(h, "yoy", by=BY, k=1.5)["mean"].isna()
    assert open_["mean"].isna().equals(unknown)


@pytest.mark.parametrize("engine", ENGINES)
def test_with_labels_adds_the_label_before_the_edges(spark, engine, h):
    new = _pandas(binstats.with_labels(_native(h, engine, spark), "yoy"))
    assert new.columns.tolist() == ["date", "size", "yoy", "yoy_lo", "yoy_hi", "count"]
    inside = new.dropna(subset=["yoy_lo"])
    expected = [
        labels((a, b))[0]
        for a, b in zip(inside["yoy_lo"], inside["yoy_hi"], strict=False)
    ]
    assert inside["yoy"].tolist() == expected
    assert new.loc[new["yoy_lo"].isna(), "yoy"].isna().all()


@pytest.mark.parametrize("engine", ENGINES)
def test_min_and_max_combine_as_min_and_max(spark, engine, panel):
    axes = {"date": None, "size": None, "yoy": GRID}
    h = binstats.histogram(panel, axes, ["count", "min_yoy", "max_yoy"])
    by_size = panel.dropna(subset=["yoy"]).groupby("size")["yoy"]
    native = _native(h, engine, spark)
    projected = _pandas(binstats.project(native, "size")).set_index("size")
    assert np.allclose(projected["min_yoy"], by_size.min().loc[projected.index])
    assert np.allclose(projected["max_yoy"], by_size.max().loc[projected.index])
    coarse = _pandas(binstats.rebin(native, "yoy", COARSE)).dropna(subset=["yoy_lo"])
    assert (coarse["min_yoy"] >= coarse["yoy_lo"]).all()
    assert (coarse["max_yoy"] < coarse["yoy_hi"]).all()


def test_reweight_does_not_scale_min_and_max(panel):
    h = binstats.histogram(
        panel, {"date": None, "size": None}, ["count", "sum_yoy", "max_yoy"]
    )
    held = binstats.reweight(
        h, group="size", ref=pd.Timestamp("2024-01-01"), along="date"
    )
    merged = held.merge(h, on=["date", "size"], suffixes=("", "_old"))
    assert np.allclose(merged["max_yoy"], merged["max_yoy_old"])
    assert not np.allclose(merged["count"], merged["count_old"])


def test_statistics_need_a_summed_weight(h):
    with pytest.raises(ValueError, match="summed measure"):
        binstats.quantile(h.assign(max_w=1.0), "yoy", weight="max_w")


@pytest.mark.parametrize("engine", ENGINES)
def test_average_is_the_exact_mean(spark, engine, panel):
    h = binstats.histogram(
        panel, {"date": None, "size": None, "yoy": GRID}, ["count", "sum_yoy"]
    )
    out = _pandas(binstats.average(_native(h, engine, spark), "yoy", by="size"))
    exact = panel.groupby("size")["yoy"].mean()  # the rows with a value
    got = out.set_index("size")["average"]
    assert np.allclose(got, exact.loc[got.index])


@pytest.mark.parametrize("engine", ENGINES)
def test_filter(spark, engine, h):
    native = _native(h, engine, spark)
    small = _pandas(binstats.filter(native, size="Small"))
    assert set(small["size"]) == {"Small"}
    both = _pandas(binstats.filter(native, size=["Small", "Large"]))
    assert len(both) == len(h)
    inside = _pandas(binstats.filter(native, yoy=slice(0.0, 0.02)))
    assert (inside["yoy_lo"] >= 0).all()
    assert (inside["yoy_hi"] <= 0.02).all()
    dropped = _pandas(binstats.remove(native, size="Small", yoy=slice(None, 0.0)))
    gone = (h["size"] == "Small") & (h["yoy_hi"] <= 0.0)
    assert len(dropped) == (~gone).sum()


def test_a_row_without_a_value_is_dropped_by_filter_and_kept_by_remove():
    h = pd.DataFrame({"g": ["a", "b", None], "count": [1, 2, 4]})
    assert binstats.filter(h, g="a")["count"].tolist() == [1]
    assert binstats.remove(h, g="a")["count"].tolist() == [2, 4]
    assert binstats.filter(h)["count"].tolist() == [1, 2, 4]  # no constraint
    assert binstats.remove(h)["count"].tolist() == [1, 2, 4]


def test_constraints_come_after_the_options():
    params = list(inspect.signature(binstats.filter).parameters)
    assert params == ["h", "strict", "sort", "constraints"]


def test_filter_wants_a_range_on_an_interval_axis(h):
    with pytest.raises(ValueError, match="range"):
        binstats.filter(h, yoy=0.01)


@pytest.mark.parametrize("engine", ENGINES)
def test_var_and_std_are_exact(spark, engine, panel):
    raw = panel.assign(yoy_sq=panel["yoy"] ** 2)
    h = binstats.histogram(
        raw, {"size": None, "yoy": GRID}, ["count", "sum_yoy", "sum_yoy_sq"]
    )
    native = _native(h, engine, spark)
    var = _pandas(binstats.var(native, "yoy", by="size", ddof=1)).set_index("size")
    std = _pandas(binstats.std(native, "yoy", by="size")).set_index("size")
    exact = panel.groupby("size")["yoy"]
    assert np.allclose(var["var"], exact.var(ddof=1).loc[var.index])
    assert np.allclose(std["std"], exact.std(ddof=0).loc[std.index])


def test_quantile_edge_caps_at_the_open_bins_own_edge():
    h = pd.DataFrame(
        {
            "g": "a",
            "x_lo": [-np.inf, 0.0, 0.1],
            "x_hi": [-0.05, 0.1, np.inf],
            "count": [30.0, 60.0, 10.0],
        }
    )
    q = binstats.quantile(h, "x", [0.1, 0.95], by="g", tail="edge")
    assert q["value"].tolist() == [-0.05, 0.1]
    only_open = h.iloc[:1]
    assert binstats.quantile(only_open, "x", 0.5, by="g", tail="edge")[
        "value"
    ].tolist() == [-0.05]


def test_edges_equal_to_nine_decimals_match_the_grid():
    grid = np.linspace(-0.3, 0.3, 61)  # -0.04999999999999999, not -0.05
    h = pd.DataFrame(
        {"x_lo": grid[:-1], "x_hi": grid[1:], "count": np.ones(len(grid) - 1)}
    )
    assert binstats.unresolved(h, "x", [-0.05, 0.05]) == []
    m = binstats.mass(h, "x", [-0.3, -0.05, 0.05, 0.3])
    assert m["count"].tolist() == [25.0, 10.0, 25.0]
    assert len(binstats.rebin(h, "x", [-0.3, -0.05, 0.05, 0.3])) == 3
