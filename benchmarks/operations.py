"""Time the histogram operations on a synthetic histogram, per engine.

Run ``uv run python benchmarks/operations.py [months]``. The histogram has a fine
growth axis (0.025-pp bins within +-15%, 1-pp bins out to +-100%, open tails), an
amount axis of seven groups and a size category; the statistics run on its
projections ``date x yoy`` (small) and ``date x amount x yoy`` (large).
"""

import sys
import time
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

import binstats

warnings.filterwarnings("ignore")
YEAR = pd.DateOffset(months=12)
#: 0.025 pp within +-15%, 1 pp to +-100%, open tails.
YOY_BINS = np.unique(
    np.round(
        np.r_[
            -np.inf,
            np.arange(-1.0, -0.15, 0.01),
            np.linspace(-0.15, 0.15, 1201),
            np.arange(0.16, 1.001, 0.01),
            np.inf,
        ],
        5,
    )
)
AMOUNT_GROUPS = [0.0, 3000.0, 6000.0, 9000.0, 12000.0, 15000.0, 18000.0, np.inf]
YOY_BANDS = [-np.inf, -0.05, -0.02, -0.0025, 0.0025, 0.01, 0.02, 0.03, 0.05, np.inf]
YOY_RIDGE_GRID = np.round(np.arange(-0.1, 0.15, 0.001), 4)


def synthetic(months: int = 72, seed: int = 0) -> pd.DataFrame:
    """Return a histogram of normal growth by date, amount group and size, a spike at zero."""
    rng = np.random.default_rng(seed)
    lo, hi = YOY_BINS[:-1], YOY_BINS[1:]
    mid = np.clip((lo + hi) / 2, -1.0, 1.0)
    frames = []
    for date in pd.date_range("2019-01-01", periods=months, freq="MS"):
        for g in range(len(AMOUNT_GROUPS) - 1):
            for size, n in (("Small", 20_000), ("Medium", 30_000), ("Large", 50_000)):
                density = np.exp(-0.5 * ((mid - 0.015 - 0.001 * g) / 0.03) ** 2)
                expected = n * (0.8 * density / density.sum() + 0.2 * (lo == -0.0025))
                counts = rng.poisson(expected)
                keep = counts > 0
                frames.append(
                    pd.DataFrame(
                        {
                            "date": date,
                            "company_size": size,
                            "amount_lo": AMOUNT_GROUPS[g],
                            "amount_hi": AMOUNT_GROUPS[g + 1],
                            "yoy_lo": lo[keep],
                            "yoy_hi": hi[keep],
                            "count": counts[keep],
                            "sum_yoy": counts[keep] * mid[keep],
                        }
                    )
                )
    histogram = pd.concat(frames, ignore_index=True)
    return histogram


def timed(label: str, engine: str, func: Callable[[], Any], repeat: int = 1) -> None:
    """Print the mean seconds of ``func`` (a lazy result is run to the end)."""
    start = time.perf_counter()
    for _ in range(repeat):
        out = func()
        if isinstance(out, pl.LazyFrame):
            out.collect()
    seconds = (time.perf_counter() - start) / repeat
    print(f"{label:<42} {engine:<7} {seconds:8.3f} s", flush=True)


def main() -> None:
    """Time each operation per engine."""
    full = synthetic(int(sys.argv[1]) if len(sys.argv) > 1 else 72)
    print(f"{len(full):,} filled cells", flush=True)
    small = binstats.project(full, "date", "yoy")
    large = binstats.project(full, "date", "amount", "yoy")
    size = binstats.project(full, "date", "company_size", "yoy")
    engines = {
        "pandas": lambda d: d,
        "polars": pl.from_pandas,
        "lazy": lambda d: pl.from_pandas(d).lazy(),
    }
    for engine, native in engines.items():
        f, s, lg = native(full), native(small), native(large)
        timed(
            "project full -> date x yoy",
            engine,
            lambda f=f: binstats.project(f, "date", "yoy"),
        )
        timed(
            "project full -> date x amount x yoy",
            engine,
            lambda f=f: binstats.project(f, "date", "amount", "yoy"),
        )
        timed(
            "rebin amount (large)",
            engine,
            lambda lg=lg: binstats.rebin(lg, "amount", AMOUNT_GROUPS),
        )
        timed(
            "quantile median by date (small)",
            engine,
            lambda s=s: binstats.quantile(s, "yoy", by="date"),
        )
        timed(
            "quantile 13 levels by date (small)",
            engine,
            lambda s=s: binstats.quantile(
                s, "yoy", list(np.linspace(0.1, 0.9, 13)), by="date"
            ),
        )
        timed(
            "quantile median by date, amount (large)",
            engine,
            lambda lg=lg: binstats.quantile(lg, "yoy", by=["date", "amount"]),
        )
        timed(
            "total by date (small)",
            engine,
            lambda s=s: binstats.total(s, "yoy", by="date"),
        )
        timed(
            "mass YOY_BANDS by date (small)",
            engine,
            lambda s=s: binstats.mass(s, "yoy", YOY_BANDS, by="date"),
        )
        timed(
            "density ridge grid by date (small)",
            engine,
            lambda s=s: binstats.density(s, "yoy", YOY_RIDGE_GRID, by="date"),
        )
        timed(
            "boxplot by date (small)",
            engine,
            lambda s=s: binstats.boxplot(s, "yoy", by="date"),
        )
        timed(
            "boxplot by date, amount (large)",
            engine,
            lambda lg=lg: binstats.boxplot(lg, "yoy", by=["date", "amount"]),
        )
        timed(
            "normalize by date (small)",
            engine,
            lambda s=s: binstats.normalize(s, by="date"),
        )
    for engine in ("pandas", "polars"):
        sz = engines[engine](size)
        timed(
            "decompose_mean yoy by size",
            engine,
            lambda engine=engine: binstats.decompose_mean(
                engines[engine](
                    full[
                        ["date", "company_size", "yoy_lo", "yoy_hi", "count", "sum_yoy"]
                    ].pipe(lambda d: binstats.project(d, "date", "company_size", "yoy"))
                ),
                "yoy",
                along="date",
                ref=YEAR,
                group="company_size",
            ),
        )
        timed(
            "decompose_quantile median by size",
            engine,
            lambda sz=sz: binstats.decompose_quantile(
                sz, "yoy", along="date", ref=YEAR, group="company_size"
            ),
        )


if __name__ == "__main__":
    main()
