"""Time the histogram operations on a synthetic histogram, per engine.

Run ``uv run python benchmarks/operations.py [months]``. The histogram has a fine
axis of train delays (0.1-minute bins from 30 early to 120 late, open tails), an axis
of five trip distances and a region; the statistics run on its projections
``date x delay`` (small) and ``date x trip x delay`` (large).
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
#: 0.1 minutes from 30 early to 120 late, open tails.
DELAY_BINS = np.r_[-np.inf, np.round(np.linspace(-30, 120, 1501), 1), np.inf]
TRIP_CLASSES = [0.0, 25.0, 80.0, 200.0, 450.0, np.inf]
DELAY_BANDS = [-np.inf, -4.0, 0.0, 4.0, 10.0, 20.0, 30.0, np.inf]
RIDGE_GRID = np.round(np.arange(-10, 50, 0.25), 2)


def synthetic(months: int = 72, seed: int = 0) -> pd.DataFrame:
    """Return a histogram of right-skewed (Gumbel) delays by date, trip distance and region."""
    rng = np.random.default_rng(seed)
    lo, hi = DELAY_BINS[:-1], DELAY_BINS[1:]
    mid = np.clip((lo + hi) / 2, -31.0, 125.0)
    frames = []
    for date in pd.date_range("2019-01-01", periods=months, freq="MS"):
        for t in range(len(TRIP_CLASSES) - 1):
            for region, n in (("North", 20_000), ("South", 30_000), ("West", 50_000)):
                below = np.exp(-np.exp(-(DELAY_BINS - 3 - t) / 6))
                counts = rng.poisson(n * np.diff(below))
                keep = counts > 0
                frames.append(
                    pd.DataFrame(
                        {
                            "date": date,
                            "region": region,
                            "trip_lo": TRIP_CLASSES[t],
                            "trip_hi": TRIP_CLASSES[t + 1],
                            "delay_lo": lo[keep],
                            "delay_hi": hi[keep],
                            "count": counts[keep],
                            "sum_delay": counts[keep] * mid[keep],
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
    small = binstats.project(full, "date", "delay")
    large = binstats.project(full, "date", "trip", "delay")
    regions = binstats.project(full, "date", "region", "delay")
    engines = {
        "pandas": lambda d: d,
        "polars": pl.from_pandas,
        "lazy": lambda d: pl.from_pandas(d).lazy(),
    }
    for engine, native in engines.items():
        f, s, lg = native(full), native(small), native(large)
        timed(
            "project full -> date x delay",
            engine,
            lambda f=f: binstats.project(f, "date", "delay"),
        )
        timed(
            "project full -> date x trip x delay",
            engine,
            lambda f=f: binstats.project(f, "date", "trip", "delay"),
        )
        timed(
            "rebin trip (large)",
            engine,
            lambda lg=lg: binstats.rebin(lg, "trip", TRIP_CLASSES),
        )
        timed(
            "quantile median by date (small)",
            engine,
            lambda s=s: binstats.quantile(s, "delay", by="date"),
        )
        timed(
            "quantile 13 levels by date (small)",
            engine,
            lambda s=s: binstats.quantile(
                s, "delay", list(np.linspace(0.1, 0.9, 13)), by="date"
            ),
        )
        timed(
            "quantile median by date, trip (large)",
            engine,
            lambda lg=lg: binstats.quantile(lg, "delay", by=["date", "trip"]),
        )
        timed(
            "total by date (small)",
            engine,
            lambda s=s: binstats.total(s, "delay", by="date"),
        )
        timed(
            "mass DELAY_BANDS by date (small)",
            engine,
            lambda s=s: binstats.mass(s, "delay", DELAY_BANDS, by="date"),
        )
        timed(
            "density ridge grid by date (small)",
            engine,
            lambda s=s: binstats.density(s, "delay", RIDGE_GRID, by="date"),
        )
        timed(
            "boxplot by date (small)",
            engine,
            lambda s=s: binstats.boxplot(s, "delay", by="date"),
        )
        timed(
            "boxplot by date, trip (large)",
            engine,
            lambda lg=lg: binstats.boxplot(lg, "delay", by=["date", "trip"]),
        )
        timed(
            "normalize by date (small)",
            engine,
            lambda s=s: binstats.normalize(s, by="date"),
        )
    for engine in ("pandas", "polars"):
        sz = engines[engine](regions)
        timed(
            "decompose_mean delay by region",
            engine,
            lambda engine=engine: binstats.decompose_mean(
                engines[engine](
                    full[
                        ["date", "region", "delay_lo", "delay_hi", "count", "sum_delay"]
                    ].pipe(lambda d: binstats.project(d, "date", "region", "delay"))
                ),
                "delay",
                along="date",
                ref=YEAR,
                group="region",
            ),
        )
        timed(
            "decompose_quantile median by region",
            engine,
            lambda sz=sz: binstats.decompose_quantile(
                sz, "delay", along="date", ref=YEAR, group="region"
            ),
        )


if __name__ == "__main__":
    main()
