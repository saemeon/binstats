"""The histogram against references computed from the raw values (pandas, numpy, scipy)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import binstats

EDGES = (-np.inf, -0.05, -0.01, 0.0, 0.01, 0.02, 0.05, np.inf)
COARSE = (-np.inf, -0.01, 0.01, np.inf)


@pytest.fixture(scope="module")
def raw():
    rng = np.random.default_rng(42)
    n = 20_000
    x = rng.normal(0.01, 0.03, n)
    x[:70] = np.repeat([e for e in EDGES if np.isfinite(e)], 70 // 6 + 1)[
        :70
    ]  # on edges
    x[70:100] = np.nan
    return pd.DataFrame(
        {
            "date": pd.to_datetime("2023-01-01")
            + pd.to_timedelta(rng.integers(0, 730, n), unit="D"),
            "g": rng.choice(["a", "b", "c"], n),
            "x": x,
            "v": rng.uniform(1000, 9000, n),
        }
    ).assign(date=lambda d: d["date"].dt.to_period("M").dt.to_timestamp())


def _cut(x, edges):
    """Bin edges per value with pandas, left-closed; NaN stays NaN."""
    codes = pd.cut(x, list(edges), right=False).cat.codes.to_numpy()
    e = np.asarray(edges)
    lo = np.where(codes >= 0, e[np.clip(codes, 0, None)], np.nan)
    hi = np.where(codes >= 0, e[np.clip(codes + 1, 0, len(e) - 1)], np.nan)
    return lo, hi


def test_binning_matches_pandas_cut(raw):
    h = binstats.histogram(raw, {"x": EDGES})
    lo, hi = _cut(raw["x"], EDGES)
    ref = (
        pd.DataFrame({"x_lo": lo, "x_hi": hi})
        .groupby(["x_lo", "x_hi"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
    )
    pd.testing.assert_frame_equal(
        h.sort_values("x_lo", na_position="last").reset_index(drop=True),
        ref.sort_values("x_lo", na_position="last").reset_index(drop=True),
        check_dtype=False,
    )
    assert h["count"].sum() == len(raw)
    # a value on an edge belongs to the bin starting there
    assert (
        h.loc[h["x_lo"] == 0.0, "count"].item()
        == ((raw["x"] >= 0) & (raw["x"] < 0.01)).sum()
    )


def test_project_and_sums_match_groupby(raw):
    h = binstats.histogram(
        raw.assign(v_sq=raw["v"] ** 2),
        {"date": None, "g": None, "x": EDGES},
        ["count", "sum_v", "sum_v_sq"],
    )
    p = binstats.project(h, "g", sort=True).set_index("g")
    ref = raw.groupby("g")["v"]
    np.testing.assert_array_equal(p["count"], ref.size())
    np.testing.assert_allclose(p["sum_v"], ref.sum(), rtol=1e-12)
    np.testing.assert_allclose(
        p["sum_v_sq"], (raw["v"] ** 2).groupby(raw["g"]).sum(), rtol=1e-12
    )
    # exact mean and variance from the measures
    mean = p["sum_v"] / p["count"]
    var = p["sum_v_sq"] / p["count"] - mean**2
    np.testing.assert_allclose(mean, ref.mean(), rtol=1e-12)
    np.testing.assert_allclose(var, ref.var(ddof=0), rtol=1e-8)


def test_rebin_equals_binning_on_the_coarse_edges(raw):
    fine = binstats.histogram(raw, {"g": None, "x": EDGES})
    coarse = binstats.histogram(raw, {"g": None, "x": COARSE})
    pd.testing.assert_frame_equal(
        binstats.rebin(fine, "x", COARSE).reset_index(drop=True),
        coarse.reset_index(drop=True),
        check_dtype=False,
    )


@pytest.mark.parametrize("freq", ["Y", "Q"])
def test_time_rebin_matches_pandas_periods(raw, freq):
    h = binstats.histogram(raw, {"date": None, "x": EDGES})
    out = binstats.project(binstats.rebin(h, "date", freq=freq), "date", sort=True)
    ref = raw.groupby(raw["date"].dt.to_period(freq).dt.to_timestamp()).size()
    np.testing.assert_array_equal(pd.to_datetime(out["date"]), ref.index)
    np.testing.assert_array_equal(out["count"], ref.to_numpy())


def test_quantile_matches_scipy_rv_histogram():
    rng = np.random.default_rng(7)
    edges = np.array([-0.1, -0.03, -0.01, 0.0, 0.004, 0.01, 0.02, 0.05, 0.2])
    rows, refs = [], {}
    for cell in range(30):
        counts = rng.integers(0, 50, len(edges) - 1)
        counts[rng.random(len(counts)) < 0.3] = 0  # empty bins: gaps in the table
        counts[rng.integers(len(counts))] += 1
        refs[cell] = stats.rv_histogram((counts, edges), density=False)
        rows += [
            {"cell": cell, "x_lo": a, "x_hi": b, "count": c}
            for a, b, c in zip(edges[:-1], edges[1:], counts, strict=True)
            if c > 0
        ]
    h = pd.DataFrame(rows)
    q = [0.01, 0.1, 0.25, 1 / 3, 0.5, 0.77, 0.9, 0.99]
    out = binstats.quantile(h, "x", q, by="cell")
    checked = 0
    for r in out.itertuples():
        ref = refs[r.cell].ppf(r.q)
        if r.value == pytest.approx(ref, abs=1e-12):
            checked += 1
            continue
        # q falls on a flat part of the cdf (empty bins): every x there has F(x) = q;
        # the quantile is the smallest such x, scipy interpolates to the largest
        cdf = refs[r.cell].cdf
        assert cdf(r.value) == pytest.approx(r.q) == cdf(ref)
        assert r.value < ref
    assert checked > 0.9 * len(out)


def test_quantile_at_a_jump_is_the_smallest_value_reaching_it():
    # 4 in [0, 1), nothing in [1, 2), 4 in [2, 3): F(x) = 0.5 on [1, 2]
    h = pd.DataFrame({"x_lo": [0.0, 2.0], "x_hi": [1.0, 3.0], "count": [4, 4]})
    out = binstats.quantile(h, "x", [0.5, 1.0])
    assert out["value"].tolist() == [1.0, 3.0]


def test_median_matches_the_grouped_data_formula():
    # textbook: L + (N/2 - F) / f * w, with the median bin [20, 30)
    h = pd.DataFrame(
        {
            "x_lo": [0.0, 10.0, 20.0, 30.0],
            "x_hi": [10.0, 20.0, 30.0, 40.0],
            "count": [5, 15, 20, 10],
        }
    )
    expected = 20 + (50 / 2 - 20) / 20 * 10
    assert binstats.quantile(h, "x")["value"].item() == pytest.approx(expected)


def test_binned_quantile_is_within_a_bin_of_the_raw_quantile(raw):
    edges = (-np.inf, *np.round(np.arange(-0.1, 0.1001, 0.0025), 6), np.inf)
    h = binstats.histogram(raw, {"g": None, "x": edges})
    out = binstats.quantile(h, "x", [0.1, 0.5, 0.9], by="g")
    for r in out.itertuples():
        exact = raw.loc[raw["g"] == r.g, "x"].dropna().quantile(r.q)
        assert abs(r.value - exact) <= 0.0025
