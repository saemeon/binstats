"""L-moments, trimmed mean, Theil / MLD, min_weight_edges and the Shapley quantile split."""

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import stats
from scipy.special import comb

import binstats

rng = np.random.default_rng(11)
AMOUNTS = rng.lognormal(8.5, 0.5, 100_000)
EDGES = [0.0, *np.arange(50, 30_001, 50), np.inf]


def _amount_histogram(amounts=AMOUNTS, **axes):
    raw = pd.DataFrame(
        {
            **axes,
            "amount": amounts,
            "amount_xlog": amounts * np.log(amounts),
            "amount_log": np.log(amounts),
        }
    )
    measures = [
        "count",
        "sum_amount",
        "max_amount",
        "sum_amount_xlog",
        "sum_amount_log",
    ]
    return binstats.histogram(raw, {**dict.fromkeys(axes), "amount": EDGES}, measures)


def _sample_lmoments(x):
    """Unbiased sample L-moments (Hosking 1990): l1, l2, t3, t4."""
    x = np.sort(x)
    n, i = len(x), np.arange(len(x))
    b = [(x * comb(i, r)).sum() / (n * comb(n - 1, r)) for r in range(4)]
    l2 = 2 * b[1] - b[0]
    l3 = 6 * b[2] - 6 * b[1] + b[0]
    l4 = 20 * b[3] - 30 * b[2] + 12 * b[1] - b[0]
    return b[0], l2, l3 / l2, l4 / l2


def test_lmoments_of_a_uniform_distribution_are_exact():
    h = pd.DataFrame(
        {"x_lo": np.arange(0, 1, 0.1), "x_hi": np.arange(0.1, 1.01, 0.1), "count": 3}
    )
    out = binstats.lmoments(h, "x").iloc[0]
    assert out["l1"] == pytest.approx(0.5)
    assert out["l2"] == pytest.approx(1 / 6)
    assert out["t3"] == pytest.approx(0.0, abs=1e-12)
    assert out["t4"] == pytest.approx(0.0, abs=1e-12)


def test_lmoments_and_trimmed_mean_match_the_raw_data():
    x = AMOUNTS[:20_000]
    h = _amount_histogram(x)
    l1, l2, t3, t4 = _sample_lmoments(x)
    out = binstats.lmoments(h, "amount", tail="minmax").iloc[0]
    assert out["l1"] == pytest.approx(l1, rel=1e-4)
    assert out["l2"] == pytest.approx(l2, rel=1e-3)
    assert out["t3"] == pytest.approx(t3, abs=2e-3)
    assert out["t4"] == pytest.approx(t4, abs=2e-3)
    trimmed = binstats.trimmed_mean(h, "amount", 0.1).iloc[0]["trimmed_mean"]
    assert trimmed == pytest.approx(stats.trim_mean(x, 0.1), rel=1e-4)


def test_trimmed_mean_ignores_open_tails_and_takes_polars():
    h = pd.DataFrame(
        {
            "x_lo": [-np.inf, 0.0, 1.0, 2.0],
            "x_hi": [0.0, 1.0, 2.0, np.inf],
            "count": [1, 4, 4, 1],
        }
    )
    assert binstats.trimmed_mean(h, "x", 0.1)["trimmed_mean"][0] == pytest.approx(1.0)
    assert np.isnan(binstats.lmoments(h, "x")["l1"][0])  # open tails: unknown
    out = binstats.trimmed_mean(pl.from_pandas(h), "x", 0.1)
    assert isinstance(out, pl.DataFrame)


def test_theil_and_mld_are_exact_and_split_into_groups():
    group = rng.integers(0, 3, len(AMOUNTS))
    h = _amount_histogram(group=group)
    mean = AMOUNTS.mean()
    theil = np.mean(AMOUNTS / mean * np.log(AMOUNTS / mean))
    mld = np.mean(np.log(mean / AMOUNTS))
    out = binstats.theil(h, "amount").iloc[0]
    assert out["theil"] == pytest.approx(theil, rel=1e-9)
    assert out["mld"] == pytest.approx(mld, rel=1e-9)
    parts = binstats.decompose_inequality(h, "amount", group="group")
    assert parts[["theil_within", "theil_between"]].to_numpy().sum() == pytest.approx(
        theil, rel=1e-9
    )
    assert parts[["mld_within", "mld_between"]].to_numpy().sum() == pytest.approx(
        mld, rel=1e-9
    )
    assert parts["share_units"].sum() == pytest.approx(1.0)
    with pytest.raises(KeyError, match="sum_amount_log"):
        binstats.theil(h.drop(columns="sum_amount_log"), "amount")


def test_min_weight_edges_merges_sparse_bins():
    h = pd.DataFrame(
        {
            "g": ["a"] * 5 + ["b"] * 5,
            "x_lo": [0.0, 1.0, 2.0, 3.0, 4.0] * 2,
            "x_hi": [1.0, 2.0, 3.0, 4.0, 5.0] * 2,
            "count": [5, 1, 4, 10, 1, 5, 5, 0, 10, 2],
        }
    )
    # both groups together: 10, 6, 4, 20, 3; the short last bin joins the one before
    assert binstats.min_weight_edges(h, "x", 5) == (0.0, 1.0, 2.0, 5.0)
    # both groups need 5: b's empty bin [2, 3) joins the next
    assert binstats.min_weight_edges(h, "x", 5, by="g") == (0.0, 1.0, 3.0, 5.0)
    assert binstats.min_weight_edges(h, "x", 6, by="g") == (0.0, 2.0, 5.0)
    coarse = binstats.rebin(h, "x", binstats.min_weight_edges(h, "x", 5))
    assert coarse.groupby("x_lo")["count"].sum().tolist() == [10, 6, 27]


def _two_groups(date, share_b, shift=0.0):
    """Group a uniform on [0, 1), b on [1, 2), plus ``shift``; b holds ``share_b``."""
    edges = np.round(np.arange(0, 3.001, 0.01), 6)
    rows = []
    for g, lo, n in (("a", 0.0, 1 - share_b), ("b", 1.0, share_b)):
        inside = (edges[:-1] >= lo + shift - 1e-9) & (
            edges[:-1] < lo + 1 + shift - 1e-9
        )
        rows.append(
            pd.DataFrame(
                {
                    "date": date,
                    "g": g,
                    "x_lo": edges[:-1][inside],
                    "x_hi": edges[1:][inside],
                    "count": n * 1000,
                }
            )
        )
    return pd.concat(rows)


def test_shapley_quantile_split_adds_up_and_separates_the_parts():
    d1, d2 = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")
    # only the mix changes: all of it is composition
    h = pd.concat([_two_groups(d1, 0.5), _two_groups(d2, 0.75)])
    out = binstats.decompose_quantile_shapley(
        h, "x", 0.5, along="date", ref=d1, groups=["g"]
    ).iloc[0]
    assert out["difference"] == pytest.approx(1 / 3)
    assert out["composition_g"] == pytest.approx(1 / 3)
    assert out["structure"] == pytest.approx(0.0, abs=1e-9)
    # mix and values change: the parts add up to the change of the median
    h = pd.concat([_two_groups(d1, 0.5), _two_groups(d2, 0.75, shift=0.5)])
    out = binstats.decompose_quantile_shapley(
        h, "x", 0.5, along="date", ref=d1, groups=["g"]
    ).iloc[0]
    medians = binstats.quantile(h, "x", by="date")["value"]
    assert out["difference"] == pytest.approx(medians[1] - medians[0])
    assert out["composition_g"] + out["structure"] == pytest.approx(out["difference"])
    assert out["composition_g"] > 0 and out["structure"] > 0
