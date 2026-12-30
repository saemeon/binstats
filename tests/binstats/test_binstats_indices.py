"""The indices of binstats (indices.py), on exact cases."""

import numpy as np
import pandas as pd
import pytest

import binstats


def _uniform(lo=0.0, hi=1.0, step=0.01, n=10, **axes):
    """Evenly spread weight on [lo, hi): every quantile is exact."""
    edges = np.round(np.arange(lo, hi + step / 2, step), 10)
    return pd.DataFrame({**axes, "x_lo": edges[:-1], "x_hi": edges[1:], "count": n})


def test_quantile_shape_of_a_uniform_distribution():
    q = binstats.quantile(_uniform(), "x", binstats.QUANTILE_SHAPE_LEVELS)
    out = binstats.quantile_shape(q).iloc[0]
    assert out["range_90_10"] == pytest.approx(0.8)
    assert out["iqr"] == pytest.approx(0.5)
    assert out["kelley"] == pytest.approx(0.0, abs=1e-12)
    assert out["bowley"] == pytest.approx(0.0, abs=1e-12)
    assert out["moors"] == pytest.approx(1.0)
    assert out["crow_siddiqui"] == pytest.approx(0.95 / 0.5)


def test_quantile_shape_and_ratios_per_group():
    h = pd.concat([_uniform(d="a"), _uniform(1.0, 2.0, d="b")])
    shape = binstats.quantile_shape(
        binstats.quantile(h, "x", binstats.QUANTILE_SHAPE_LEVELS, by="d")
    )
    assert shape["iqr"].tolist() == pytest.approx([0.5, 0.5])
    q = binstats.quantile(h, "x", [0.1, 0.5, 0.9], by="d")
    ratios = binstats.quantile_ratios(q).set_index("d")
    assert ratios.loc["b", "ratio_90_10"] == pytest.approx(1.9 / 1.1)
    assert ratios.loc["b", "ratio_50_10"] == pytest.approx(1.5 / 1.1)


def test_shares_above_and_between():
    h = pd.concat([_uniform(d="a"), _uniform(d="b")])
    assert binstats.share_above(_uniform(), "x", 0.3)["share_above"][0] == (
        pytest.approx(0.7)
    )
    at = pd.DataFrame({"d": ["a", "b"], "x": [0.25, 0.8]})  # a point per group
    out = binstats.share_above(h, "x", at, by="d")
    assert out["share_above"].tolist() == pytest.approx([0.75, 0.2])
    assert binstats.share_between(_uniform(), "x", 0.2, 0.5)["share_between"][0] == (
        pytest.approx(0.3)
    )
    assert binstats.share_between(h, "x", upper=0.1, by="d")[
        "share_between"
    ].tolist() == (pytest.approx([0.1, 0.1]))


def test_lorenz_and_share_ratios_match_the_raw_data():
    rng = np.random.default_rng(3)
    amounts = rng.lognormal(8.5, 0.5, 200_000)
    h = binstats.histogram(
        pd.DataFrame({"amount": amounts}),
        {"amount": [0.0, *np.arange(100, 40_001, 100), np.inf]},
        ["count", "sum_amount", "max_amount"],
    )
    s = np.sort(amounts)
    raw = np.cumsum(s) / s.sum()
    curve = binstats.lorenz(h, "amount", [0.2, 0.5, 0.8])
    for q, low, up in curve[["q", "lorenz_lower", "lorenz_upper"]].itertuples(
        index=False
    ):
        exact = raw[int(q * len(s)) - 1]
        assert low - 1e-4 <= exact <= up + 1e-4  # the bounds bracket the raw curve
        assert up - low < 1e-3  # and are close on 100-wide bins
    curve = binstats.lorenz(h, "amount", binstats.SHARE_RATIO_LEVELS)
    ratios = binstats.share_ratios(curve).iloc[0]
    l20, l40, l80, l90 = (raw[int(q * len(s)) - 1] for q in (0.2, 0.4, 0.8, 0.9))
    for name, exact in (("s80_s20", (1 - l80) / l20), ("palma", (1 - l90) / l40)):
        assert ratios[f"{name}_lower"] <= exact * 1.001
        assert ratios[f"{name}_upper"] >= exact * 0.999
        assert ratios[f"{name}_lower"] == pytest.approx(exact, rel=1e-2)


def test_lorenz_bounds_bracket_coarse_bins_with_an_open_top():
    rng = np.random.default_rng(0)
    x = rng.lognormal(8, 0.6, 20_000)
    edges = [0, 1000, 2000, 3000, 5000, 8000, 13000, np.inf]
    h = binstats.histogram(pd.DataFrame({"x": x}), {"x": edges}, ["count", "sum_x"])
    curve = binstats.lorenz(h, "x", [0.2, 0.5, 0.8, 1.0])
    s = np.sort(x)
    raw = np.cumsum(s) / s.sum()
    for q, low, up in curve[["q", "lorenz_lower", "lorenz_upper"]].itertuples(
        index=False
    ):
        exact = 1.0 if q == 1 else raw[int(q * len(s)) - 1]
        assert low <= exact + 1e-9
        assert exact <= up + 1e-9


def test_the_quantile_after_reweight_holds_the_mix():
    d1, d2 = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")
    h = pd.concat(
        [
            _uniform(n=10, date=d1, g="a"),
            _uniform(1.0, 2.0, n=10, date=d1, g="b"),
            _uniform(n=10, date=d2, g="a"),
            _uniform(1.0, 2.0, n=30, date=d2, g="b"),  # b's share up to 3/4
        ]
    )
    actual = binstats.quantile(h, "x", by="date")["value"]
    assert actual.tolist() == pytest.approx([1.0, 1 + 1 / 3])
    same_mix = binstats.reweight(h, group="g", ref=d1, along="date")
    fixed = binstats.quantile(same_mix, "x", by="date")
    assert fixed["value"].tolist() == pytest.approx([1.0, 1.0])


def test_quantile_curves():
    h = pd.concat([_uniform(0.0, 2.0, d="a"), _uniform(0.0, 2.0, n=10, d="b")])
    h.loc[(h["d"] == "a") & (h["x_lo"] >= 1.0), "count"] = 0  # a: uniform on [0, 1)
    out = binstats.quantile_curves(h, "x", [0.25, 0.5], along="d", ref="a")
    assert out["difference"].tolist() == pytest.approx([0.25, 0.5])
    assert out["growth"].tolist() == pytest.approx([1.0, 1.0])


def test_pooled_reference_with_any_weight():
    # two groups with counts and amount sums that differ in shape
    a = _uniform(0.0, 1.0, n=10, g="a").assign(sum_w=lambda d: 3.0 * d["x_lo"] + 1)
    b = _uniform(0.0, 1.0, n=30, g="b").assign(sum_w=1.0)
    h = pd.concat([a, b], ignore_index=True)
    whole = h.groupby(["x_lo", "x_hi"], as_index=False)[["count", "sum_w"]].sum()
    expected = binstats.quantile(whole, "x", [0.5], weight="sum_w")["value"][0]
    out = binstats.quantile_curves(
        h, "x", [0.5], along="g", ref="pooled", weight="sum_w"
    )
    assert out["value_ref"].tolist() == pytest.approx([expected, expected])
    # the others of "a" are "b" alone
    others = binstats.quantile_curves(
        h, "x", [0.5], along="g", ref="others", weight="sum_w"
    ).set_index("g")
    only_b = binstats.quantile(b, "x", [0.5], weight="sum_w")["value"][0]
    assert others.loc["a", "value_ref"] == pytest.approx(only_b)
    d = binstats.distance(h, "x", along="g", ref="pooled", weight="sum_w")
    assert len(d) == 2
    p = binstats.polarization(h, "x", along="g", ref="pooled", weight="sum_w")
    assert len(p) == 2
