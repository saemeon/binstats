"""Every public binstats function gives the same result on every engine."""

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest

import binstats

GRID = (-np.inf, -0.1, -0.02, -0.005, 0.0, 0.005, 0.01, 0.02, 0.05, 0.1, np.inf)
ENGINES = ["polars", "polars_lazy", "spark"]
BY = ["date", "size"]
YEAR = pd.DateOffset(months=12)
DATED_TARGET = pd.DataFrame(
    {
        "date": pd.to_datetime(
            ["2023-01-01", "2023-02-01", "2024-01-01", "2024-02-01"] * 2
        ),
        "size": ["Small"] * 4 + ["Large"] * 4,
        "share": [0.3, 0.35, 0.4, 0.45, 0.7, 0.65, 0.6, 0.55],
    }
)
YOY_TARGET = pd.DataFrame(
    {"yoy_lo": GRID[:-1], "yoy_hi": GRID[1:], "share": np.full(len(GRID) - 1, 0.1)}
)


@pytest.fixture(scope="module")
def h():
    rng = np.random.default_rng(1)
    n = 6000
    yoy = rng.normal(0.015, 0.03, n)
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(
                rng.choice(["2023-01-01", "2023-02-01", "2024-01-01", "2024-02-01"], n)
            ),
            "size": rng.choice(["Small", "Large"], n),
            "yoy": yoy,
            "level": rng.lognormal(8, 0.5, n),
        }
    )
    out = binstats.histogram(
        panel, {"date": None, "size": None, "yoy": GRID}, ["count", "sum_yoy"]
    )
    # float weights too: the exact quantile selection must not depend on them
    return out.assign(share=out["count"] / out["count"].sum())


@pytest.fixture(scope="module")
def levels():
    rng = np.random.default_rng(2)
    x = rng.lognormal(8, 0.5, 4000)
    edges = [0.0, 1000, 2000, 3000, 5000, 8000, np.inf]
    return binstats.histogram(
        pd.DataFrame({"g": rng.choice(["a", "b"], len(x)), "x": x}),
        {"g": None, "x": edges},
        ["count", "sum_x"],
    )


def _native(frame, engine, spark):
    if engine == "polars":
        return pl.from_pandas(frame)
    if engine == "polars_lazy":
        return pl.from_pandas(frame).lazy()
    return spark.createDataFrame(frame)


def _pandas(native):
    if isinstance(native, pd.DataFrame):
        return native
    out = nw.from_native(native)
    if out.implementation.is_pyspark():
        return out.to_native().toPandas()
    out = out.collect() if isinstance(out, nw.LazyFrame) else out
    return out.to_pandas()


def _is_text(column):
    # pandas 2 holds strings as object, pandas 3 as str
    return column.dtype == object or pd.api.types.is_string_dtype(column)


def _same(a, b):
    a, b = a.copy(), b.copy()
    for frame in (a, b):
        for c in frame.columns:
            if "date" in c and _is_text(frame[c]):
                frame[c] = frame[c].astype(str)
            elif "date" in c:
                frame[c] = pd.to_datetime(frame[c]).astype(str)
    # the cell columns, and the evaluation points of cdf
    keys = [c for c in a.columns if _is_text(a[c]) or c in ("q", "bin", "yoy")]
    keys += [c for c in a.columns if c.endswith(("_lo", "_hi")) and c not in keys]
    a = a.sort_values(keys).reset_index(drop=True)
    b = b.sort_values(keys).reset_index(drop=True)[a.columns]
    a.columns.name = b.columns.name = None
    pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=1e-9)


FUNCTIONS = {
    "project": lambda h: binstats.project(h, "date", "yoy"),
    "filter": lambda h: binstats.filter(h, yoy=slice(0.0, None)),
    "remove": lambda h: binstats.remove(h, size="Small", yoy=slice(None, 0.0)),
    "rebin": lambda h: binstats.rebin(h, "yoy", (-np.inf, 0.0, np.inf)),
    "normalize": lambda h: binstats.normalize(h, by="date"),
    "normalize_ref": lambda h: binstats.normalize(
        h, by=["date", "size"], ref=YEAR, along="date"
    ),
    "reweight": lambda h: binstats.reweight(h, group="size", ref=YEAR, along="date"),
    "reweight_pooled": lambda h: binstats.reweight(
        h, group="size", ref="pooled", along="date"
    ),
    "reweight_target": lambda h: binstats.reweight(
        h,
        group="size",
        ref=pd.DataFrame({"size": ["Small", "Large"], "share": [0.3, 0.7]}),
        along="date",
    ),
    "reweight_target_dated": lambda h: binstats.reweight(
        h, group="size", ref=DATED_TARGET, along="date", observed="pooled"
    ),
    "reweight_raking": lambda h: binstats.reweight(
        h,
        group=["size", "yoy"],
        ref={"size": {"Small": 0.3, "Large": 0.7}, "yoy": YOY_TARGET},
        strict=False,  # the lowest yoy bin is empty
    ),
    "bins": lambda h: binstats.bins(h, "yoy", by=BY),
    "quantile": lambda h: binstats.quantile(h, "yoy", by=BY),
    "quantiles_edge": lambda h: binstats.quantile(
        h, "yoy", [0.1, 0.5, 0.9], by=BY, tail="edge"
    ),
    "quantile_share": lambda h: binstats.quantile(h, "yoy", by=BY, weight="share"),
    "quantile_mean_split": lambda h: binstats.quantile(
        h, "yoy", by=BY, spread="mean_split"
    ),
    "cdf": lambda h: binstats.cdf(h, "yoy", [-0.01, 0.0, 0.03], by=BY),
    "total": lambda h: binstats.total(h, "yoy", by=BY),
    "average": lambda h: binstats.average(h, "yoy", by=BY),
    "mean_fenced_edge": lambda h: binstats.mean(h, "yoy", by=BY, k=1.5, tail="edge"),
    "boxplot": lambda h: binstats.boxplot(h, "yoy", by=BY),
    "mad": lambda h: binstats.mad(h, "yoy", by=BY),
    "huber": lambda h: binstats.huber(h, "yoy", by=BY),
    "trimmed_mean": lambda h: binstats.trimmed_mean(h, "yoy", 0.1, by=BY),
    "lmoments_edge": lambda h: binstats.lmoments(h, "yoy", by=BY, tail="edge"),
    "share_above": lambda h: binstats.share_above(h, "yoy", 0.0, by=BY),
    "share_between": lambda h: binstats.share_between(h, "yoy", -0.02, 0.02, by=BY),
    "quantile_shape": lambda h: binstats.quantile_shape(
        binstats.quantile(h, "yoy", binstats.QUANTILE_SHAPE_LEVELS, by=BY)
    ),
    "fixed_composition": lambda h: binstats.quantile(
        binstats.reweight(h, group="size", ref="pooled", along="date"),
        "yoy",
        0.5,
        by="date",
    ),
    "quantile_curves": lambda h: binstats.quantile_curves(
        h, "yoy", [0.5], along="date", ref=YEAR
    ),
    "distance": lambda h: binstats.distance(h, "yoy", along="date", ref=YEAR),
    "distance_pooled": lambda h: binstats.distance(
        h, "yoy", along="date", ref="pooled"
    ),
    "divergence": lambda h: binstats.divergence(h, "yoy", along="date", ref=YEAR),
    "decompose_quantile": lambda h: binstats.decompose_quantile(
        h, "yoy", 0.5, along="date", ref=YEAR, group="size"
    ),
    "decompose_mean": lambda h: binstats.decompose_mean(
        h, "yoy", along="date", ref=YEAR, group="size"
    ),
    "pair": lambda h: binstats.pair(
        h, along="date", ref=YEAR, keys=["size"], measures=["count"]
    ),
}

LEVEL_FUNCTIONS = {
    "gini": lambda h: binstats.gini(h, "x", by="g"),
    "lorenz": lambda h: binstats.lorenz(h, "x", [0.2, 0.5], by="g"),
    "share_ratios": lambda h: binstats.share_ratios(
        binstats.lorenz(h, "x", binstats.SHARE_RATIO_LEVELS, by="g")
    ),
    "quantile_pareto": lambda h: binstats.quantile(h, "x", 0.99, by="g", tail="pareto"),
}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", FUNCTIONS)
def test_functions_are_the_same_on_every_engine(spark, engine, name, h):
    if engine == "spark" and spark is None:
        pytest.skip("no Spark")
    f = FUNCTIONS[name]
    _same(_pandas(f(h)), _pandas(f(_native(h, engine, spark))))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", LEVEL_FUNCTIONS)
def test_level_functions_are_the_same_on_every_engine(spark, engine, name, levels):
    if engine == "spark" and spark is None:
        pytest.skip("no Spark")
    f = LEVEL_FUNCTIONS[name]
    _same(_pandas(f(levels)), _pandas(f(_native(levels, engine, spark))))


@pytest.mark.parametrize("engine", ["pandas", "polars", "polars_lazy"])
def test_binstats_builds_on_every_engine(engine):
    panel = pd.DataFrame({"g": ["a", "a", "b", "b"], "x": [0.1, np.nan, 0.5, 5.0]})
    native = panel if engine == "pandas" else _native(panel, engine, None)
    out = _pandas(binstats.histogram(native, {"g": None, "x": (0.0, 1.0, 2.0)}))
    expected = binstats.histogram(panel, {"g": None, "x": (0.0, 1.0, 2.0)})
    _same(expected, out)


def test_quantile_picks_one_bin_for_float_weights():
    # 0.7 + 0.2 is 0.8999999999999999: q = 0.9 hit no bin when the bins were
    # tested with cum - w
    h = pd.DataFrame(
        {"x_lo": [0.0, 1.0, 2.0], "x_hi": [1.0, 2.0, 3.0], "w": [0.7, 0.2, 0.1]}
    )
    h = h.rename(columns={"w": "share"})
    for engine in ("pandas", "polars", "polars_lazy"):
        native = h if engine == "pandas" else _native(h, engine, None)
        out = _pandas(binstats.quantile(native, "x", 0.9, weight="share"))
        assert len(out) == 1
        assert out["value"].item() == pytest.approx(2.0)


def test_quantile_gives_null_for_a_group_without_weight():
    h = pd.DataFrame(
        {
            "g": ["a", "a", "b"],
            "x_lo": [0.0, 1.0, 0.0],
            "x_hi": [1.0, 2.0, 1.0],
            "count": [1, 3, 0],
        }
    )
    out = binstats.quantile(h, "x", by="g").set_index("g")["value"]
    assert out["a"] == pytest.approx(4 / 3)
    assert np.isnan(out["b"])


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", FUNCTIONS)
def test_results_stay_in_the_input_library(spark, engine, name, h):
    if engine == "spark" and spark is None:
        pytest.skip("no Spark")
    native = _native(h, engine, spark)
    out = FUNCTIONS[name](native)
    assert type(out) is type(native), f"{name} on {engine} returned {type(out)}"


@pytest.mark.parametrize("engine", ["pandas", *ENGINES])
def test_narrow_integer_measures_are_summed_in_64_bits(spark, engine):
    if engine == "spark" and spark is None:
        pytest.skip("no Spark")
    h = pd.DataFrame(
        {
            "g": ["a", "a", "b"],
            "x_lo": [0.0, 1.0, 0.0],
            "x_hi": [1.0, 2.0, 1.0],
            "count": np.array([2**30, 2**30, 1], dtype="int32"),
        }
    )
    native = h if engine == "pandas" else _native(h, engine, spark)
    projected = _pandas(binstats.project(native, "g", sort=True))
    assert projected["count"].tolist() == [2**31, 1]
    total = _pandas(binstats.total(native, "x", by="g"))
    assert total["total"].tolist() == [2**31, 1]
    shares = _pandas(binstats.normalize(native, by="g", sort=True))
    assert shares["share"].tolist() == [0.5, 0.5, 1.0]
