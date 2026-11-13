"""What the cells store about the values inside a bin: means, min and max, a Pareto tail."""

import numpy as np
import pandas as pd
import pytest

import binstats

rng = np.random.default_rng(5)


@pytest.fixture(scope="module")
def skewed():
    # right-skewed values on coarse bins, with sums, min and max per cell
    raw = pd.DataFrame({"x": rng.lognormal(0.0, 0.6, 50_000)})
    edges = [0.0, 0.5, 1.0, 2.0, 4.0, np.inf]
    return raw, binstats.histogram(
        raw, {"x": edges}, ["count", "sum_x", "min_x", "max_x"]
    )


def test_bin_means_make_the_mean_exact(skewed):
    raw, h = skewed
    assert binstats.mean(h, "x")["mean"].item() == pytest.approx(raw["x"].mean())
    without = h.drop(columns=["sum_x"])
    assert np.isnan(binstats.mean(without, "x")["mean"].item())  # open bins unknown
    edge = binstats.mean(without, "x", tail="edge")["mean"].item()
    assert abs(edge - raw["x"].mean()) > 1e-3  # midpoints and edges: off


def test_min_and_max_close_the_open_bins(skewed):
    raw, h = skewed
    top = binstats.quantile(h, "x", 0.999, tail="minmax")["value"].item()
    assert np.isfinite(top)
    assert top <= raw["x"].max()
    assert np.isnan(
        binstats.quantile(h.drop(columns=["max_x"]), "x", 0.999)["value"].item()
    )


def test_mean_split_is_closer_to_the_raw_quantiles(skewed):
    raw, h = skewed
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    exact = np.quantile(raw["x"], q)
    uniform = binstats.quantile(h, "x", q)["value"].to_numpy()
    split = binstats.quantile(h, "x", q, spread="mean_split")["value"].to_numpy()
    assert np.abs(split - exact).mean() < np.abs(uniform - exact).mean()
    # the split keeps every bin's weight: the cdf at the edges is unchanged
    edges = [0.5, 1.0, 2.0, 4.0]
    a = binstats.cdf(h, "x", edges)["cdf"].to_numpy()
    b = binstats.cdf(h, "x", edges, spread="mean_split")["cdf"].to_numpy()
    assert np.allclose(a, b)
    with pytest.raises(KeyError, match="needs the measures"):
        binstats.quantile(h.drop(columns=["sum_x"]), "x", spread="mean_split")


def test_pareto_tail_for_an_open_top_bin():
    alpha, lower = 3.0, 1.0
    raw = pd.DataFrame({"x": lower * (1 - rng.random(200_000)) ** (-1 / alpha)})
    h = binstats.histogram(raw, {"x": [1.0, 1.5, 2.0, np.inf]}, ["count", "sum_x"])
    got = binstats.quantile(h, "x", [0.95, 0.99], tail="pareto")["value"].to_numpy()
    exact = np.quantile(raw["x"], [0.95, 0.99])
    assert np.allclose(got, exact, rtol=0.03)
    assert binstats.quantile(h, "x", 0.99)["value"].isna().all()  # no tail: null


def test_quantile_tail_edge_caps_at_the_outermost_finite_edge():
    import polars as pl

    h = pd.DataFrame(
        {
            "g": ["a"] * 3 + ["b"] * 2,
            "x_lo": [-np.inf, 0.0, 1.0, 0.0, 2.0],
            "x_hi": [0.0, 1.0, np.inf, 2.0, np.inf],
            "count": [50, 10, 40, 10, 10],
        }
    )
    plain = binstats.quantile(h, "x", [0.1, 0.9], by="g")
    assert plain["value"].isna().sum() == 3  # a: both tails, b: the top
    edge = binstats.quantile(h, "x", [0.1, 0.5, 0.9], by="g", tail="edge")
    got = edge.set_index(["g", "q"])["value"]
    assert got[("a", 0.1)] == 0.0 and got[("a", 0.9)] == 1.0
    assert got[("b", 0.1)] == pytest.approx(0.4)  # inside the finite bin [0, 2)
    assert got[("b", 0.9)] == 2.0
    polars = binstats.quantile(pl.from_pandas(h), "x", 0.9, by="g", tail="edge")
    assert sorted(polars["value"].to_list()) == [1.0, 2.0]
