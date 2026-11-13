"""binstats.check, describe and schema."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

import binstats


@pytest.fixture
def h():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01"] * 3 + ["2024-02-01"] * 2),
            "size": ["Small", "Small", "Large", "Small", "Large"],
            "yoy_lo": [-np.inf, 0.0, 0.0, 0.01, np.nan],
            "yoy_hi": [0.0, 0.01, np.inf, np.inf, np.nan],
            "count": [3, 4, 2, 5, 1],
            "sum_yoy": [-0.1, 0.02, 0.08, 0.3, 0.0],
        }
    )


def test_check_passes_a_valid_histogram(h):
    binstats.check(h)
    binstats.check(pl.from_pandas(h, nan_to_null=True))


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"yoy_hi": [0.0, 0.01, np.inf, np.inf, 0.2]}, "one edge missing"),
        ({"yoy_lo": [-np.inf, 0.02, 0.0, 0.01, np.nan]}, "lo >= hi"),
        ({"count": [3, -4, 2, 5, 1]}, "negative count"),
        ({"yoy_lo": [-np.inf, -0.01, 0.0, 0.01, np.nan]}, "overlap"),
        ({"size": ["Small", "Small", "Large", "Small", "Small"]}, None),
    ],
)
def test_check_names_the_problem(h, change, problem):
    bad = h.assign(**change)
    if problem is None:  # a valid change
        binstats.check(bad)
        return
    with pytest.raises(ValueError, match=problem):
        binstats.check(bad, level="full")


def test_check_refuses_a_cell_twice(h):
    with pytest.raises(ValueError, match="more than once"):
        binstats.check(pd.concat([h, h.iloc[[0]]]), level="full")
    binstats.check(pd.concat([h, h.iloc[[0]]]))  # rows: one pass, no group-by


def test_describe_reads_a_parquet_file_lazily(h, tmp_path):
    path = tmp_path / "h.parquet"
    h.to_parquet(path)
    d = binstats.describe(pl.scan_parquet(path)).set_index("name")
    assert d.loc["date", "kind"] == "time"
    assert pd.Timestamp(d.loc["date", "last"]) == pd.Timestamp("2024-02-01")
    assert d.loc["size", "kind"] == "category"
    assert (d.loc["size", "first"], d.loc["size", "last"]) == ("Large", "Small")
    assert d.loc["yoy", "kind"] == "interval"
    assert (d.loc["yoy", "first"], d.loc["yoy", "last"]) == (-np.inf, np.inf)
    assert (d.loc["count", "first"], d.loc["count", "last"]) == (1, 5)
    assert d.loc["cells", "last"] == 5


def test_project_sorts_lazy_results_on_request(h):
    shuffled = pl.from_pandas(h.sample(frac=1, random_state=1)).lazy()
    out = binstats.project(shuffled, "yoy", "date", sort=True).collect().to_pandas()
    keys = ["date", "yoy_lo", "yoy_hi"]
    # rows without a value (null edges) last, on every engine
    assert out.equals(out.sort_values(keys, ignore_index=True, na_position="last"))


def test_describe_a_frame(h):
    d = binstats.describe(h).set_index("name")
    assert d.loc["yoy", "kind"] == "interval"
    assert (d.loc["size", "first"], d.loc["size", "last"]) == ("Large", "Small")
    assert d.loc["cells", "last"] == 5


@pytest.mark.parametrize("engine", ["polars_lazy", "spark"])
def test_check_on_lazy_engines(spark, engine, h):
    def native(frame):
        return (
            pl.from_pandas(frame).lazy()
            if engine == "polars_lazy"
            else spark.createDataFrame(frame)
        )

    clean = h.dropna()  # Spark keeps NaN as a value, not as null
    binstats.check(native(clean))
    with pytest.raises(ValueError, match="overlap"):
        binstats.check(
            native(clean.assign(yoy_lo=[-np.inf, -0.01, 0.0, 0.01])), level="full"
        )


def test_schema_reads_the_axes_and_refuses_a_broken_contract(h):
    s = binstats.schema(h)
    assert {name: a.kind for name, a in s.axes.items()} == {
        "date": "time",
        "size": "category",
        "yoy": "interval",
    }
    assert s.axes["yoy"].columns == ("yoy_lo", "yoy_hi")
    assert list(s.measures) == ["count", "sum_yoy"]
    # a lone edge column is a category axis (e.g. groups keyed by their lower edge)
    assert binstats.schema(h.drop(columns="yoy_hi")).axes["yoy_lo"].kind == "category"
    with pytest.raises(ValueError, match="not numeric"):
        binstats.schema(h.assign(share_class="A"))
    with pytest.raises(ValueError, match="level must be"):
        binstats.check(h, level="deep")
    binstats.check(h, level="schema")


@pytest.mark.parametrize("name", ["sort", "strict"])
def test_an_axis_named_like_an_option_is_refused(name):
    h = pd.DataFrame({name: ["a", "b"], "count": [1, 2]})
    with pytest.raises(ValueError, match="reserved"):
        binstats.filter(h, **{name: "a"})
    with pytest.raises(ValueError, match="reserved"):
        binstats.check(h)
