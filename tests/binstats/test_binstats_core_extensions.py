"""binstats.gini, divergence, polarization."""

import numpy as np
import pandas as pd
import pytest

import binstats

rng = np.random.default_rng(9)


def _gini(v):
    v = np.sort(v)
    n = len(v)
    return (2 * np.arange(1, n + 1) - n - 1).dot(v) / (n * v.sum())


@pytest.mark.parametrize("step", [1000, 250])
def test_gini_bounds_bracket_the_exact_value(step):
    amounts = rng.lognormal(8.5, 0.5, 100_000)
    edges = [0.0, *np.arange(1000, 20_001, step), np.inf]
    h = binstats.histogram(
        pd.DataFrame({"amount": amounts}),
        {"amount": edges},
        ["count", "sum_amount", "max_amount"],
    )
    out = binstats.gini(h, "amount").iloc[0]
    assert out["gini_lower"] <= _gini(amounts) <= out["gini_upper"]
    assert out["gini_upper"] - out["gini_lower"] < (0.03 if step == 1000 else 0.005)


def _two(a, b, edges):
    raw = pd.DataFrame(
        {"s": ["a"] * len(a) + ["b"] * len(b), "x": np.concatenate([a, b])}
    )
    return binstats.histogram(raw, {"s": None, "x": edges})


def test_divergence():
    edges = np.arange(-6, 6.01, 0.1)
    same = binstats.divergence(
        _two(np.zeros(10) + 0.05, np.zeros(10) + 0.05, edges), "x", along="s", ref="a"
    ).iloc[0]
    assert same[["tv", "hellinger", "js", "kl"]].abs().max() < 1e-12
    apart = binstats.divergence(
        _two(np.zeros(5) - 1, np.zeros(5) + 1, edges), "x", along="s", ref="a"
    ).iloc[0]
    assert apart["tv"] == pytest.approx(1.0)
    assert apart["hellinger"] == pytest.approx(1.0)
    assert apart["js"] == pytest.approx(np.log(2))
    assert np.isinf(apart["kl"])


def test_divergence_needs_common_bins():
    h = pd.DataFrame(
        {"s": ["a", "b"], "x_lo": [0.0, 0.5], "x_hi": [1.0, 1.5], "count": [1, 1]}
    )
    with pytest.raises(ValueError, match="rebin both"):
        binstats.divergence(h, "x", along="s", ref="a")


def test_polarization():
    edges = np.arange(-8, 8.01, 0.05)
    base = rng.normal(0.0, 1.0, 200_000)
    same = binstats.polarization(
        _two(base, rng.normal(0.0, 1.0, 200_000), edges), "x", along="s", ref="a"
    ).iloc[0]
    assert abs(same["mrp"]) < 0.01
    shifted = binstats.polarization(
        _two(base, rng.normal(1.0, 1.0, 200_000), edges), "x", along="s", ref="a"
    ).iloc[0]
    assert abs(shifted["mrp"]) < 0.01  # median-adjusted: a shift is not polarization
    wider = binstats.polarization(
        _two(base, rng.normal(0.0, 1.5, 200_000), edges), "x", along="s", ref="a"
    ).iloc[0]
    assert wider["mrp"] > 0.1
    assert wider["lrp"] == pytest.approx(wider["urp"], abs=0.02)
    assert wider["mrp"] == pytest.approx((wider["lrp"] + wider["urp"]) / 2)
    narrower = binstats.polarization(
        _two(base, rng.normal(0.0, 0.7, 200_000), edges), "x", along="s", ref="a"
    ).iloc[0]
    assert narrower["mrp"] < -0.1
