"""The vectorised Lorenz bounds, composed indices on one projection."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

import binstats
from binstats import _dense


@pytest.fixture
def levels():
    rng = np.random.default_rng(3)
    edges = np.r_[0.0, np.arange(1000, 8001, 500), np.inf]
    rows = []
    for g in range(30):
        keep = rng.random(len(edges) - 1) < 0.7
        lo, hi = edges[:-1][keep], edges[1:][keep]
        n = rng.integers(1, 30, keep.sum()).astype(float)
        mean = np.where(
            np.isfinite(hi), lo + (hi - lo) * rng.random(keep.sum()), lo * 1.4
        )
        rows.append(
            pd.DataFrame(
                {"g": g, "x_lo": lo, "x_hi": hi, "count": n, "sum_x": n * mean}
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_lorenz_shared_grid_equals_per_group_rows(levels, monkeypatch):
    q = [0.1, 0.5, 0.9, 1.0]
    dense = binstats.lorenz(levels, "x", q, by="g")
    monkeypatch.setattr(_dense, "_grid", lambda *a, **k: None)  # per-group rows
    loop = binstats.lorenz(levels, "x", q, by="g")
    pd.testing.assert_frame_equal(dense, loop, check_exact=False, rtol=1e-12)


@pytest.fixture
def growth():
    rng = np.random.default_rng(0)
    edges = np.r_[-np.inf, np.round(np.arange(-0.05, 0.0501, 0.0025), 4), np.inf]
    dates = pd.date_range("2022-01-01", periods=15, freq="MS")
    rows = [
        pd.DataFrame(
            {
                "date": d,
                "size_lo": size,
                "size_hi": size + 10.0,
                "x_lo": edges[:-1],
                "x_hi": edges[1:],
                "count": rng.integers(0, 20, len(edges) - 1),
            }
        )
        for d in dates
        for size in (0.0, 10.0)
    ]
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize(
    "call",
    [
        lambda h: binstats.share_above(h, "x", [0.0, 0.01], by="date"),
        lambda h: binstats.share_between(h, "x", -0.0025, 0.0025, by="date"),
    ],
)
def test_composed_indices_agree_on_pandas_and_lazy(growth, call):
    eager = call(growth)
    lazy = call(pl.from_pandas(growth).lazy()).collect().to_pandas()
    pd.testing.assert_frame_equal(eager, lazy, check_exact=False, rtol=1e-12)


def test_share_above_takes_points_per_group_in_the_input_library(growth):
    lazy = pl.from_pandas(growth).lazy()
    at = binstats.quantile(lazy, "x", 0.5, by="date").rename({"value": "x"})
    out = binstats.share_above(lazy, "x", at, by="date").collect()
    assert out["share_above"].is_between(0.4, 0.6).all()


def test_decompose_quantile_levels_equal_single_calls(growth):
    kw = {"along": "date", "ref": pd.DateOffset(months=12), "group": "size_lo"}
    both = binstats.decompose_quantile(growth, "x", [0.25, 0.5], **kw)
    for q in (0.25, 0.5):
        single = binstats.decompose_quantile(growth, "x", q, **kw)
        part = both[both["q"] == q].drop(columns="q").reset_index(drop=True)
        pd.testing.assert_frame_equal(part, single, check_exact=False, rtol=1e-12)

