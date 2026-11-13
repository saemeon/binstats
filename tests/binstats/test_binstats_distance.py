"""binstats.distance: Kolmogorov-Smirnov, Wasserstein-1, P(X > Y)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import binstats


def test_two_shifted_uniforms_with_different_bins():
    # level "b" on [0.5, 1.5), its reference "a" on [0, 1): the bins differ
    h = pd.DataFrame(
        {"s": ["a", "b"], "x_lo": [0.0, 0.5], "x_hi": [1.0, 1.5], "count": [10, 30]}
    )
    out = binstats.distance(h, "x", along="s", ref="a").iloc[0]
    assert out["ks"] == pytest.approx(0.5)
    assert out["wasserstein"] == pytest.approx(0.5)
    assert out["auc"] == pytest.approx(
        1 - 0.125
    )  # P(X > Y) for X ~ U(.5,1.5), Y ~ U(0,1)


def test_against_scipy_on_fine_bins():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0.0, 1.0, 100_000), rng.normal(0.3, 1.4, 100_000)
    edges = np.round(np.arange(-12, 12.001, 0.01), 2)
    raw = pd.DataFrame(
        {"s": ["a"] * len(a) + ["b"] * len(b), "x": np.concatenate([a, b])}
    )
    h = binstats.histogram(raw, {"s": None, "x": edges})
    out = binstats.distance(h, "x", along="s", ref="a").iloc[0]
    assert out["wasserstein"] == pytest.approx(
        stats.wasserstein_distance(b, a), rel=0.01
    )
    assert out["ks"] == pytest.approx(stats.ks_2samp(b, a).statistic, abs=0.005)
    # P(X > Y) for X ~ N(0.3, 1.4), Y ~ N(0, 1): Phi(0.3 / sqrt(1.4^2 + 1))
    assert out["auc"] == pytest.approx(stats.norm.cdf(0.3 / np.sqrt(2.96)), abs=0.003)


def test_open_tails_that_differ_leave_wasserstein_unknown():
    h = pd.DataFrame(
        {
            "s": ["a", "a", "b", "b"],
            "x_lo": [0.0, 1.0, 0.0, 1.0],
            "x_hi": [1.0, np.inf, 1.0, np.inf],
            "count": [5, 5, 2, 8],
        }
    )
    out = binstats.distance(h, "x", along="s", ref="a").iloc[0]
    assert np.isnan(out["wasserstein"])
    assert out["ks"] == pytest.approx(0.3)


def test_each_group_against_the_others():
    rng = np.random.default_rng(3)
    raw = pd.DataFrame(
        {"g": rng.choice(["u", "v", "w"], 9000), "x": rng.normal(0, 1, 9000)}
    )
    raw.loc[raw["g"] == "w", "x"] += 1.0
    h = binstats.histogram(raw, {"g": None, "x": np.arange(-8, 9.01, 0.05)})
    out = binstats.distance(h, "x", along="g", ref="others").set_index("g")
    # the others of u include the shifted w, so u is not at 0; w is clearly further
    assert out.loc["w", "ks"] > 1.5 * out.loc["u", "ks"]
    assert out.loc["w", "auc"] > 0.7  # noqa: PLR2004
