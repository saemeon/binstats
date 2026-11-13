"""binstats.mode, half_width, mad, huber."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

import binstats

EDGES = (-np.inf, *np.round(np.arange(-0.2, 0.2001, 0.001), 4), np.inf)
GRID = np.round(np.arange(-0.15, 0.1501, 0.001), 4)


@pytest.fixture(scope="module")
def gauss():
    rng = np.random.default_rng(0)
    raw = pd.DataFrame(
        {
            "g": np.repeat(["a", "b"], 200_000),
            "x": np.concatenate(
                [rng.normal(0.02, 0.03, 200_000), rng.normal(-0.01, 0.02, 200_000)]
            ),
        }
    )
    return binstats.histogram(raw, {"g": None, "x": EDGES})


def test_mad_is_exact_on_even_bins():
    # uniform on [0, 1): median 0.5, half the weight within 0.25 of it
    h = pd.DataFrame({"x_lo": [0.0, 0.5], "x_hi": [0.5, 1.0], "count": [10, 10]})
    assert binstats.mad(h, "x")["mad"].item() == pytest.approx(0.25)


def test_shape_of_gaussians(gauss):
    sd = pd.Series({"a": 0.03, "b": 0.02})
    mu = pd.Series({"a": 0.02, "b": -0.01})
    mad = binstats.mad(gauss, "x", by="g").set_index("g")["mad"]
    assert np.allclose(1.4826 * mad, sd, rtol=0.01)
    huber = binstats.huber(gauss, "x", by="g").set_index("g")["huber"]
    assert np.allclose(huber, mu, atol=0.001)


def test_mode_and_half_widths_of_an_exact_gaussian():
    # expected counts, no sampling noise: N(0.01, 0.02) on 0.1 pp bins
    from scipy import stats  # noqa: PLC0415

    edges = np.round(np.arange(-0.1, 0.1201, 0.001), 4)
    counts = np.diff(stats.norm.cdf(edges, 0.01, 0.02)) * 1e6
    h = pd.DataFrame({"x_lo": edges[:-1], "x_hi": edges[1:], "count": counts})
    grid = np.round(np.arange(-0.0995, 0.12, 0.001), 4)  # the bin midpoints
    dens = binstats.density(h, "x", grid)
    assert binstats.mode(dens, "x")["mode"].item() == pytest.approx(0.0095, abs=0.0011)
    hw = binstats.half_width(dens, "x").iloc[0]
    # each side to half a grid step (the mode is a grid point), the width exactly
    assert hw["left"] == pytest.approx(1.1774 * 0.02, abs=0.0006)
    assert hw["right"] == pytest.approx(1.1774 * 0.02, abs=0.0006)
    assert hw["left"] + hw["right"] == pytest.approx(2 * 1.1774 * 0.02, rel=0.005)
    two = binstats.half_width(dens, "x", np.exp(-2)).iloc[0]
    assert (two["left"] + two["right"]) / (hw["left"] + hw["right"]) == pytest.approx(
        1.70, rel=0.02
    )


def test_huber_lies_between_median_and_mean():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(0.0, 0.01, 9000), rng.normal(0.15, 0.01, 1000)])
    raw = pd.DataFrame({"x": x})
    h = binstats.histogram(raw, {"x": EDGES})
    median = binstats.quantile(h, "x")["value"].item()
    huber = binstats.huber(h, "x")["huber"].item()
    assert median < huber < x.mean()


def test_on_polars(gauss):
    out = binstats.mad(pl.from_pandas(gauss), "x", by="g")
    assert isinstance(out, pl.DataFrame)
    assert out.columns == ["g", "mad"]
