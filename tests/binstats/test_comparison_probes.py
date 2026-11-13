"""Design probes: extensions built only from the histogram core, to test the design.

Each helper here is what the extension would cost; the tests check it is exact.
"""

import numpy as np
import pandas as pd
import pytest

import binstats
from binstats.comparison import _sides

YEAR = pd.DateOffset(months=12)
EDGES = (-np.inf, *np.round(np.arange(-0.1, 0.1001, 0.005), 4), np.inf)


@pytest.fixture(scope="module")
def raw():
    rng = np.random.default_rng(3)
    n = 20_000
    date = rng.choice(pd.to_datetime(["2024-01-01", "2025-01-01"]), n)
    size = rng.choice(["Small", "Large"], n, p=[0.6, 0.4])
    later = date == pd.Timestamp("2025-01-01")
    size = np.where(later & (rng.random(n) < 0.15), "Large", size)  # mix shifts
    yoy = rng.normal(np.where(size == "Large", 0.02, 0.01) + 0.002 * later, 0.02)
    return pd.DataFrame({"date": date, "size": size, "yoy": yoy})


@pytest.fixture(scope="module")
def h(raw):
    return binstats.histogram(
        raw.assign(yoy_sq=raw["yoy"] ** 2),
        {"date": None, "size": None, "yoy": EDGES},
        ["count", "sum_yoy", "sum_yoy_sq"],
    )


# --- probe 1: variance within and between groups, from count, sum, sum of squares


def variance_components(h, value, group, by):
    p = binstats.project(h, by, group)
    n, s, q = p["count"], p[f"sum_{value}"], p[f"sum_{value}_sq"]
    total = p.groupby(by)[["count", f"sum_{value}"]].transform("sum")
    overall = total[f"sum_{value}"] / total["count"]
    share, mean = n / total["count"], s / n
    p["within"] = share * (q / n - mean**2)
    p["between"] = share * (mean - overall) ** 2
    return p.groupby(by)[["within", "between"]].sum()


def test_variance_components_are_exact(raw, h):
    out = variance_components(h, "yoy", "size", "date")
    population = raw.groupby("date")["yoy"].var(ddof=0)
    assert np.allclose(out.sum(axis=1), population, rtol=1e-12)


# --- probe 2: median split by reweighting, both orders averaged -----------------


def median_decomposition(h, value, group):
    def median(x):
        return binstats.quantile(x, value, by="date").set_index("date")["value"]

    later_as_earlier = binstats.reweight(
        h, group=group, ref=YEAR, along="date"
    )  # later months, earlier mix
    earlier_as_later = binstats.reweight(
        h, group=group, ref=-YEAR, along="date"
    )  # earlier months, later mix
    q, q_lm, q_el = median(h), median(later_as_earlier), median(earlier_as_later)
    t1 = q_lm.index
    t0 = t1 - YEAR
    difference = q.loc[t1].to_numpy() - q.loc[t0].to_numpy()
    composition = (
        (q.loc[t1].to_numpy() - q_lm.loc[t1].to_numpy())
        + (q_el.loc[t0].to_numpy() - q.loc[t0].to_numpy())
    ) / 2
    return pd.DataFrame(
        {
            "composition": composition,
            "structure": difference - composition,
            "difference": difference,
        },
        index=t1,
    )


def test_median_split_adds_up_and_has_the_right_sign(h):
    out = median_decomposition(h, "yoy", "size")
    row = out.iloc[0]
    assert row["composition"] + row["structure"] == pytest.approx(row["difference"])
    assert row["composition"] > 0  # the mix moved toward Large, which grows faster
    assert row["structure"] > 0  # and every group grew 0.2 pp faster


# --- probe 3: the paired comparison table, ready for any further leaf -----------


def test_sides_give_any_leaf_both_ends(h):
    w = _sides(h, "date", YEAR, ["size"], ["count", "sum_yoy", "sum_yoy_sq"])
    assert {"count_ref", "sum_yoy_ref", "sum_yoy_sq_ref"} <= set(w.columns)
