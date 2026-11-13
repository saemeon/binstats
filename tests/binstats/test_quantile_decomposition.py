"""binstats.decompose_quantile (Daly, Hobijn & Wiles 2012) and binstats.cdf."""

import numpy as np
import pandas as pd
import pytest

import binstats
from binstats import decompose_quantile

T0, T1 = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")
YEAR = pd.DateOffset(months=12)
EDGES = (-np.inf, *np.round(np.arange(-0.1, 0.1001, 0.0025), 5), np.inf)


def _hist(spec, seed=0):
    """``spec``: (date, size) -> (n, mean growth); normal draws, sd 2%."""
    rng = np.random.default_rng(seed)
    raw = pd.concat(
        [
            pd.DataFrame({"date": d, "size": s, "yoy": rng.normal(m, 0.02, n)})
            for (d, s), (n, m) in spec.items()
        ]
    )
    return binstats.histogram(raw, {"date": None, "size": None, "yoy": EDGES})


def _medians(h):
    return binstats.quantile(h, "yoy", by="date").set_index("date")["value"]


def _split(h):
    out = decompose_quantile(h, "yoy", along="date", ref=YEAR, group="size")
    return out, out[["composition", "structure", "difference"]].sum()


def test_cdf_matches_the_raw_data_at_bin_edges():
    rng = np.random.default_rng(1)
    raw = pd.DataFrame(
        {"g": rng.choice(["a", "b"], 5000), "yoy": rng.normal(0, 0.02, 5000)}
    )
    h = binstats.histogram(raw, {"g": None, "yoy": EDGES})
    out = binstats.cdf(h, "yoy", [-0.01, 0.0, 0.02], by="g")
    for r in out.itertuples():
        assert r.cdf == ((raw["g"] == r.g) & (raw["yoy"] < r.yoy)).sum()


def test_median_split_adds_up_exactly():
    h = _hist(
        {
            (T0, "Small"): (6000, 0.010),
            (T0, "Large"): (4000, 0.020),
            (T1, "Small"): (5000, 0.012),
            (T1, "Large"): (5000, 0.022),
        }
    )
    _, s = _split(h)
    m = _medians(h)
    assert s["difference"] == pytest.approx(m[T1] - m[T0], abs=1e-14)
    assert s["composition"] > 0  # the mix moved toward Large, which grows faster
    assert s["structure"] > 0  # both groups grew faster


def test_only_the_groups_shift():
    # same shares, every group 0.4 pp higher: no composition
    h = _hist(
        {
            (T0, "Small"): (6000, 0.010),
            (T0, "Large"): (4000, 0.020),
            (T1, "Small"): (6000, 0.014),
            (T1, "Large"): (4000, 0.024),
        },
        seed=2,
    )
    _, s = _split(h)
    assert abs(s["composition"]) < 0.1 * abs(s["structure"])


def test_only_the_mix_shifts():
    # the same group distributions (same draws), shares 60/40 -> 40/60: no structure
    rng = np.random.default_rng(3)
    small, large = rng.normal(0.01, 0.02, 6000), rng.normal(0.03, 0.02, 6000)
    raw = pd.concat(
        [
            pd.DataFrame({"date": T0, "size": "Small", "yoy": small}),
            pd.DataFrame({"date": T0, "size": "Large", "yoy": large[:4000]}),
            pd.DataFrame({"date": T1, "size": "Small", "yoy": small[:4000]}),
            pd.DataFrame({"date": T1, "size": "Large", "yoy": large}),
        ]
    )
    h = binstats.histogram(raw, {"date": None, "size": None, "yoy": EDGES})
    _, s = _split(h)
    assert abs(s["structure"]) < 0.1 * abs(s["composition"])
    assert s["composition"] > 0


def test_a_group_on_one_side_only_is_entry():
    h = _hist(
        {
            (T0, "Small"): (6000, 0.010),
            (T1, "Small"): (6000, 0.010),
            (T1, "Micro"): (3000, -0.02),  # enters, low growth
        },
        seed=4,
    )
    out, s = _split(h)
    micro = out.set_index("size").loc["Micro"]
    assert micro["share_ref"] == 0
    assert micro["structure"] == pytest.approx(0.0)
    assert micro["composition"] < 0  # low-growth entrants lower the median
    m = _medians(h)
    assert s["difference"] == pytest.approx(m[T1] - m[T0], abs=1e-14)


def test_equal_medians_give_finite_terms():
    # the same distribution in both years: w0 == w1, the density at w0 is used
    one = _hist({(T0, "Small"): (5000, 0.01), (T0, "Large"): (5000, 0.02)}, seed=5)
    h = pd.concat([one, one.assign(date=T1)], ignore_index=True)
    out, s = _split(h)
    assert s["difference"] == pytest.approx(0.0, abs=1e-15)
    assert out[["composition", "structure"]].notna().all().all()


def test_on_polars():
    import polars as pl  # noqa: PLC0415

    h = _hist({(T0, "Small"): (3000, 0.01), (T1, "Small"): (3000, 0.015)}, seed=6)
    new = decompose_quantile(
        pl.from_pandas(h), "yoy", along="date", ref=YEAR, group="size"
    )
    old = decompose_quantile(h, "yoy", along="date", ref=YEAR, group="size")
    assert np.allclose(new["difference"], old["difference"])


@pytest.mark.parametrize("ref", ["pooled", "others"])
def test_median_of_each_group_against_the_pooled_total(ref):
    rng = np.random.default_rng(7)
    raw = pd.DataFrame(
        {
            "date": T1,
            "size": rng.choice(["Small", "Large"], 8000),
            "amount": rng.choice(["low", "high"], 8000),
        }
    )
    raw["yoy"] = rng.normal(np.where(raw["size"] == "Large", 0.02, 0.01), 0.02)
    h = binstats.histogram(
        raw, {"date": None, "size": None, "amount": None, "yoy": EDGES}
    )
    out = decompose_quantile(h, "yoy", along="size", ref=ref, group="amount", by="date")
    got = out.groupby("size")["difference"].sum()
    for size, diff in got.items():
        own = binstats.quantile(h[h["size"] == size], "yoy")["value"].item()
        rest = h if ref == "pooled" else h[h["size"] != size]
        other = binstats.quantile(rest, "yoy")["value"].item()
        assert diff == pytest.approx(own - other, abs=1e-14)


def test_several_quantiles_at_once():
    h = _hist(
        {
            (T0, "Small"): (6000, 0.010),
            (T0, "Large"): (4000, 0.020),
            (T1, "Small"): (5000, 0.012),
            (T1, "Large"): (5000, 0.022),
        }
    )
    out = decompose_quantile(
        h, "yoy", [0.1, 0.5, 0.9], along="date", ref=YEAR, group="size"
    )
    assert out.columns[0] == "q"
    for level, part in out.groupby("q"):
        q = binstats.quantile(h, "yoy", level, by="date").set_index("date")["value"]
        assert part["difference"].sum() == pytest.approx(q[T1] - q[T0], abs=1e-14)
