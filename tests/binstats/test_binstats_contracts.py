"""Documented options, the vectorised path and the return library, function by function."""

import inspect
import re

import numpy as np
import pandas as pd
import polars as pl
import pytest

import binstats
from binstats import _dense

YEAR = pd.DateOffset(months=12)
GRID = [-np.inf, *np.round(np.arange(-0.05, 0.0501, 0.01), 2), np.inf]


@pytest.fixture(scope="module")
def h():
    rng = np.random.default_rng(5)
    n = 8000
    panel = pd.DataFrame(
        {
            "date": pd.to_datetime(
                rng.choice(pd.date_range("2023-01-01", periods=14, freq="MS"), n)
            ),
            "g": rng.choice(["a", "b"], n),
            "x": rng.normal(0.01, 0.03, n),
        }
    )
    return binstats.histogram(
        panel,
        {"date": None, "g": None, "x": GRID},
        ["count", "sum_x", "min_x", "max_x"],
    )


def _reduce(lo, hi, w):
    return [float(w.sum())]


#: one call per function with ``tail``, everything else fixed
CALLS = {
    "bins": lambda h, **kw: binstats.bins(h, "x", by="g", **kw),
    "boxplot": lambda h, **kw: binstats.boxplot(h, "x", by="g", **kw),
    "cdf": lambda h, **kw: binstats.cdf(h, "x", [0.0, 0.02], by="g", **kw),
    "decompose_quantile": lambda h, **kw: binstats.decompose_quantile(
        h, "x", 0.5, along="date", ref=YEAR, group="g", **kw
    ),
    "decompose_quantile_shapley": lambda h, **kw: binstats.decompose_quantile_shapley(
        h, "x", 0.5, along="date", ref=YEAR, groups=["g"], **kw
    ),
    "density": lambda h, **kw: binstats.density(
        h, "x", np.arange(-0.045, 0.05, 0.01), by="g", **kw
    ),
    "distance": lambda h, **kw: binstats.distance(
        h, "x", along="date", ref=YEAR, by="g", **kw
    ),
    "fixed_composition_quantile": lambda h, **kw: binstats.fixed_composition_quantile(
        h, "x", group="g", ref="pooled", along="date", **kw
    ),
    "gini": lambda h, **kw: binstats.gini(h, "x", by="g", **kw),
    "huber": lambda h, **kw: binstats.huber(h, "x", by="g", **kw),
    "lmoments": lambda h, **kw: binstats.lmoments(h, "x", by="g", **kw),
    "lorenz": lambda h, **kw: binstats.lorenz(h, "x", [0.5], by="g", **kw),
    "mad": lambda h, **kw: binstats.mad(h, "x", by="g", **kw),
    "mass": lambda h, **kw: binstats.mass(h, "x", [-np.inf, 0.0, np.inf], by="g", **kw),
    "mean": lambda h, **kw: binstats.mean(h, "x", by="g", **kw),
    "per_group": lambda h, **kw: binstats.per_group(
        h, "x", _reduce, ["total"], by="g", **kw
    ),
    "polarization": lambda h, **kw: binstats.polarization(
        h, "x", along="date", ref=YEAR, by="g", **kw
    ),
    "quantile": lambda h, **kw: binstats.quantile(h, "x", by="g", **kw),
    "quantile_curves": lambda h, **kw: binstats.quantile_curves(
        h, "x", [0.25, 0.5], along="date", ref=YEAR, **kw
    ),
    "share_above": lambda h, **kw: binstats.share_above(h, "x", [0.0], by="g", **kw),
    "share_between": lambda h, **kw: binstats.share_between(
        h, "x", -0.01, 0.01, by="g", **kw
    ),
    "trimmed_mean": lambda h, **kw: binstats.trimmed_mean(h, "x", 0.1, by="g", **kw),
    "whiskers": lambda h, **kw: binstats.whiskers(h, "x", by="g", **kw),
}


def _function(name):
    return getattr(binstats, name)


def _documented_tails(name):
    found = re.search(r"tail : \{([^}]*)\}", inspect.getdoc(_function(name)))
    return [
        None if v.strip() == "None" else v.strip().strip("'")
        for v in found[1].split(",")
    ]


def test_every_function_with_tail_has_a_call():
    functions = [
        n for n in binstats.__all__ if inspect.isfunction(getattr(binstats, n))
    ]
    with_tail = {
        n
        for n in functions
        if "tail" in inspect.signature(getattr(binstats, n)).parameters
        and not n.startswith("prep_")  # chart tables: always pandas
    }
    assert with_tail == set(CALLS)


@pytest.mark.parametrize("name", CALLS)
def test_documented_tails_are_accepted_and_others_rejected(h, name):
    documented = _documented_tails(name)
    for tail in documented:
        CALLS[name](h, tail=tail)
    for tail in {"edge", "minmax", "pareto", "spline"} - set(documented):
        with pytest.raises(ValueError, match="tail"):
            CALLS[name](h, tail=tail)


#: statistics on groups x bins arrays: a shared grid, or each group's own bins
DENSE = [
    "mad",
    "huber",
    "lmoments",
    "trimmed_mean",
    "gini",
    "lorenz",
    "mass",
    "density",
    "distance",
    "polarization",
]


@pytest.mark.parametrize("tail", [None, "minmax"])
@pytest.mark.parametrize("name", DENSE)
def test_shared_grid_equals_per_group_rows(h, name, tail, monkeypatch):
    dense = CALLS[name](h, tail=tail)
    monkeypatch.setattr(_dense, "_grid", lambda *a, **k: None)  # per-group rows
    loop = CALLS[name](h, tail=tail)
    pd.testing.assert_frame_equal(
        dense.reset_index(drop=True),
        loop.reset_index(drop=True),
        check_dtype=False,
        rtol=1e-10,
    )


#: functions without ``tail``, besides those in the engine-parity matrix
OTHERS = {
    "average": lambda h: binstats.average(h, "x", by="g"),
    # measures on a statistic's result: the result's engine carries through
    "half_width": lambda h: binstats.half_width(
        binstats.density(h, "x", np.arange(-0.045, 0.05, 0.01), by="g"), "x"
    ),
    "mode": lambda h: binstats.mode(
        binstats.density(h, "x", np.arange(-0.045, 0.05, 0.01), by="g"), "x"
    ),
    "quantile_ratios": lambda h: binstats.quantile_ratios(
        binstats.quantile(h, "x", [0.1, 0.5, 0.9], by="g")
    ),
    "quantile_shape": lambda h: binstats.quantile_shape(
        binstats.quantile(h, "x", binstats.QUANTILE_SHAPE_LEVELS, by="g")
    ),
    "share_ratios": lambda h: binstats.share_ratios(
        binstats.lorenz(h, "x", binstats.SHARE_RATIO_LEVELS, by="g")
    ),
    "divergence": lambda h: binstats.divergence(h, "x", along="date", ref=YEAR, by="g"),
    "with_labels": lambda h: binstats.with_labels(h, "x"),
    "decompose_mean_shapley": lambda h: binstats.decompose_mean_shapley(
        h, "x", along="date", ref=YEAR, groups=["g"]
    ),
    "decompose_growth": lambda h: binstats.decompose_growth(
        h, "count", along="date", ref=YEAR, group="g"
    ),
}


@pytest.mark.parametrize("name", [*CALLS, *OTHERS])
def test_results_stay_in_the_input_library(h, name):
    native = pl.from_pandas(h).lazy()
    call = CALLS.get(name) or OTHERS[name]
    out = call(native)
    assert isinstance(out, pl.LazyFrame), f"{name} returned {type(out)}"


def test_cdf_at_a_missing_point_is_null():
    h = pd.DataFrame(
        {
            "x_lo": [-np.inf, -0.0025, 0.0025],
            "x_hi": [-0.0025, 0.0025, np.inf],
            "count": [10, 1, 1],
        }
    )
    assert np.isnan(binstats.quantile(h, "x")["value"].item())  # in the open bin
    assert np.isnan(binstats.cdf(h, "x", [np.nan])["cdf"].item())
    assert np.isnan(binstats.share_above(h, "x", [np.nan])["share_above"].item())


def test_min_weight_edges_counts_a_group_without_key():
    h = pd.DataFrame(
        {
            "g": ["a", "a", "a", None, None, None],
            "x_lo": [0.0, 1.0, 2.0] * 2,
            "x_hi": [1.0, 2.0, 3.0] * 2,
            "count": [5, 5, 5, 1, 9, 5],
        }
    )
    # the group without a key holds 1 in [0, 1): that bin must merge with the next
    assert binstats.min_weight_edges(h, "x", 5, by="g") == (0.0, 2.0, 3.0)


def test_decompose_quantile_keeps_a_group_in_an_open_bin():
    dates = pd.to_datetime(["2023-01-01", "2024-01-01"])
    rows = [  # group b lies wholly in the open top bin
        pd.DataFrame(
            {
                "date": d,
                "g": ["a", "a", "b"],
                "x_lo": [0.0, 1.0, 2.0],
                "x_hi": [1.0, 2.0, np.inf],
                "count": [5, 5, 1],
            }
        )
        for d in dates
    ]
    h = pd.concat(rows, ignore_index=True)
    out = binstats.decompose_quantile(h, "x", 0.5, along="date", ref=YEAR, group="g")
    assert set(out["g"]) == {"a", "b"}


def test_pandas_results_label_columns_as_pandas_does():
    # a pivot over quantile levels leaves object labels; pandas 3 types names as str
    rng = np.random.default_rng(0)
    panel = pd.DataFrame({"g": rng.choice(["a", "b"], 400), "x": rng.normal(size=400)})
    h = binstats.histogram(panel, {"g": None, "x": (-np.inf, -1.0, 0.0, 1.0, np.inf)})
    expected = pd.Index(["g"]).dtype
    for out in (
        binstats.quantile_shape(
            binstats.quantile(h, "x", binstats.QUANTILE_SHAPE_LEVELS, by="g")
        ),
        binstats.quantile_ratios(binstats.quantile(h, "x", [0.1, 0.5, 0.9], by="g")),
        binstats.share_between(h, "x", -0.5, 0.5, by="g"),
    ):
        assert out.columns.dtype == expected
        assert out.columns.name is None
