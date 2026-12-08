"""Synthetic histograms and a synthetic map, to try the viewer on (not data).

Three histograms over twelve regions laid out on a grid of squares:

- ``growth_histogram``: yearly growth of a quantity by date, region, region of origin
  and size class; each region with its own typical growth and share of zeros, a dip
  every December, most units coming from their own region;
- ``stock_histogram``: units and totals at both ends of a year by date, region and
  class (stay, move, enter, exit), for the contributions to the total's change;
- ``amount_histogram``: positive amounts by date, region and group, log-normal, with
  the sums of the amount, its square, log and x log x.
"""

import functools
from math import erf, sqrt

import numpy as np
import polars as pl

from binstats.viz import Geography

#: The regions on a grid of equal squares: ``(column, row)``.
TILES = {
    "A": (0, 0), "B": (1, 0), "C": (2, 0), "D": (3, 0),
    "E": (0, 1), "F": (1, 1), "G": (2, 1), "H": (3, 1),
    "I": (0, 2), "J": (1, 2), "K": (2, 2), "L": (3, 2),
}  # fmt: skip
#: Relative size of each region.
SIZE = dict(
    zip(TILES, (900, 600, 480, 400, 300, 330, 250, 210, 200, 160, 120, 90), strict=True)
)
#: Half the width of the zero band of growth.
ZERO_TOL = 0.0025
#: 0.5-pp bins of growth from -5.25% to 10.25%, aligned on the zero band, open ends.
GROWTH_EDGES = [-np.inf, *np.round(np.arange(-0.0525, 0.1026, 0.005), 6), np.inf]
#: Bands of growth for the share charts.
GROWTH_BANDS = (
    -np.inf,
    -0.05,
    -0.02,
    -ZERO_TOL,
    ZERO_TOL,
    0.01,
    0.02,
    0.03,
    0.05,
    np.inf,
)
#: Size classes: edges and their shares of the units.
SIZE_CLASSES = (0.0, 3000.0, 6000.0, 9000.0, 12000.0, 15000.0, 18000.0, np.inf)
SIZE_SHARES = (0.12, 0.30, 0.27, 0.15, 0.08, 0.04, 0.04)
#: Amount bins: 500 wide up to 20'000, open above.
AMOUNT_EDGES = [*np.arange(0.0, 20001.0, 500.0), np.inf]
#: Groups and their level relative to the region's.
GROUPS = {"north": 1.05, "south": 1.0, "east": 1.1}


def names() -> dict[str, str]:
    """Return each region's name by key."""
    return {key: f"Region {key}" for key in TILES}


@functools.cache
def shapes() -> dict:
    """Return the regions as a GeoJSON FeatureCollection of unit squares (lon = column, lat = -row)."""
    features = []
    for key, (column, row) in TILES.items():
        x, y = float(column), -float(row)
        ring = [[x, y], [x + 1, y], [x + 1, y - 1], [x, y - 1], [x, y]]
        features.append(
            {
                "type": "Feature",
                "id": key,
                "properties": {"name": names()[key]},
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        )
    collection = {"type": "FeatureCollection", "features": features}
    return collection


def centres() -> dict[str, tuple[float, float]]:
    """Return each region's centre ``(lon, lat)``: the middle of its square."""
    return {key: (column + 0.5, -row - 0.5) for key, (column, row) in TILES.items()}


def geography() -> Geography:
    """Return the regions as a ``binstats.viz`` geography: shapes, centres, tile grid, the whole."""
    return Geography(
        shapes=shapes(), centres=centres(), tiles=TILES, total="All regions"
    )


@functools.cache
def growth_histogram(*, seed: int = 0) -> pl.DataFrame:
    """Return the growth histogram: date, region, origin, size, growth; count, sum_growth."""
    rng = np.random.default_rng(seed)
    dates = pl.date_range(pl.date(2022, 1, 1), pl.date(2025, 12, 1), "1mo", eager=True)
    lo, hi = np.array(GROWTH_EDGES[:-1]), np.array(GROWTH_EDGES[1:])
    mid = np.clip((lo + hi) / 2, -0.06, 0.11)
    zero = lo == -ZERO_TOL
    middle = centres()
    frames = []
    for region in TILES:
        typical, zeros = rng.normal(0.019, 0.003), rng.uniform(0.12, 0.30)
        # origin: the region itself for most, the three nearest regions for the rest
        nearest = sorted(
            TILES, key=lambda k: np.hypot(*np.subtract(middle[k], middle[region]))
        )[1:4]
        origins = [region, *nearest]
        origin_shares = np.array([0.82, 0.09, 0.06, 0.03])
        for d, date in enumerate(dates):
            december = date.month == 12
            for s, size_share in enumerate(SIZE_SHARES):
                mean = (
                    typical
                    + 0.0006 * s
                    - (0.004 if december else 0.0)
                    + 0.001 * np.sin(d / 5)
                )
                density = np.exp(-0.5 * ((mid - mean) / 0.012) ** 2)
                shares = (1 - zeros) * density / density.sum() + zeros * zero
                expected = (
                    SIZE[region] * 40 * size_share * np.outer(origin_shares, shares)
                )
                counts = rng.poisson(expected)
                o, y = np.nonzero(counts)
                frames.append(
                    pl.DataFrame(
                        {
                            "date": date,
                            "region": region,
                            "origin": np.array(origins)[o],
                            "size_lo": SIZE_CLASSES[s],
                            "size_hi": SIZE_CLASSES[s + 1],
                            "growth_lo": lo[y],
                            "growth_hi": hi[y],
                            "count": counts[o, y].astype(np.int64),
                            "sum_growth": counts[o, y] * mid[y],
                        }
                    )
                )
    histogram = pl.concat(frames)
    return histogram


#: Classes of the stock histogram: which end a unit is counted at.
CLASSES = {
    "stay": (True, True),
    "move": (True, True),
    "enter": (True, False),
    "exit": (False, True),
}


@functools.cache
def stock_histogram(*, seed: int = 1) -> pl.DataFrame:
    """Return a stock histogram by region: date, region, class; units and totals at both ends.

    ``sum_n_t`` / ``sum_n_b``: units now and a year earlier; ``sum_total_t`` /
    ``sum_total_b``: their total; ``count``. Each region has its own level, growth and
    trend of its number of units.
    """
    rng = np.random.default_rng(seed)
    dates = pl.date_range(pl.date(2023, 1, 1), pl.date(2025, 12, 1), "1mo", eager=True)
    rows = []
    for region in TILES:
        level, growth, trend = (
            6000 * rng.normal(1, 0.08),
            rng.normal(0.019, 0.003),
            rng.normal(0, 0.01),
        )
        units = SIZE[region] * 40
        for date in dates:
            noise = rng.normal(0, 0.002)
            shares = {
                "stay": 0.86,
                "move": 0.04,
                "enter": 0.07 + trend,
                "exit": 0.07 - trend,
            }
            for cls, share in shares.items():
                n = int(rng.poisson(units * max(share, 0.001)))
                at_t, at_b = CLASSES[cls]
                each = {"enter": 0.9, "exit": 0.95, "move": 0.97}.get(cls, 1.0) * level
                total_b = n * each if at_b else 0.0
                if cls == "stay":
                    total_t = total_b * (1 + growth + noise)
                elif cls == "move":
                    total_t = total_b * (1 + growth + noise) * 1.05
                else:
                    total_t = n * each if at_t else 0.0
                rows.append(
                    (
                        date,
                        region,
                        cls,
                        n,
                        n if at_t else 0,
                        n if at_b else 0,
                        total_t,
                        total_b,
                    )
                )
    columns = [
        "date",
        "region",
        "class",
        "count",
        "sum_n_t",
        "sum_n_b",
        "sum_total_t",
        "sum_total_b",
    ]
    histogram = pl.DataFrame(rows, schema=columns, orient="row")
    return histogram


#: The parts of the total's change, in drawing order.
PARTS = {
    "stay": "Units staying: their change",
    "move": "Units moving: their change",
    "net_count": "Net change in units",
    "enter": "Entries: against the mean",
    "exit": "Exits: against the mean",
}


def contributions(h: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """Return each part's contribution to the yearly change of the total, per date and group of ``keys``.

    Fractions of the date's total a year earlier; the base mean is the date's over the
    whole histogram passed, so the parts of all groups of a date add up to the growth of
    its total.
    """
    by = ["date", *keys]
    base = h.group_by("date").agg(
        base_total=pl.col("sum_total_b").sum(),
        base_mean=pl.col("sum_total_b").sum() / pl.col("sum_n_b").sum(),
    )
    sums = (
        h.group_by(*by, "class")
        .agg(pl.col("sum_n_t", "sum_n_b", "sum_total_t", "sum_total_b").sum())
        .join(base, on="date")
    )
    change = pl.col("sum_total_t") - pl.col("sum_total_b")
    at_mean = (pl.col("sum_n_t") - pl.col("sum_n_b")) * pl.col("base_mean")
    parts = sums.with_columns(
        stay=pl.when(pl.col("class") == "stay").then(change).otherwise(0.0),
        move=pl.when(pl.col("class") == "move").then(change).otherwise(0.0),
        net_count=at_mean,
        enter=pl.when(pl.col("class") == "enter").then(change - at_mean).otherwise(0.0),
        exit=pl.when(pl.col("class") == "exit").then(change - at_mean).otherwise(0.0),
    )
    table = (
        parts.group_by(by)
        .agg(*(pl.col(p).sum() / pl.col("base_total").first() for p in PARTS))
        .unpivot(index=by, variable_name="part", value_name="contribution")
        .sort(*by, "part")
    )
    return table


@functools.cache
def amount_histogram(*, seed: int = 2) -> pl.DataFrame:
    """Return a histogram of positive amounts: date, region, group, amount; count and the sums of the amount, its square, log and x log x.

    Log-normal amounts per region and group, growing about 2% a year; the stored sums
    allow exact means, variances and Theil indices.
    """
    rng = np.random.default_rng(seed)
    dates = pl.date_range(pl.date(2024, 1, 1), pl.date(2025, 12, 1), "1mo", eager=True)
    lo, hi = np.array(AMOUNT_EDGES[:-1]), np.array(AMOUNT_EDGES[1:])
    mid = np.where(np.isinf(hi), lo * 1.25, (lo + hi) / 2)
    frames = []
    for region in TILES:
        level, spread = 6200 * rng.normal(1, 0.08), rng.uniform(0.38, 0.5)
        for group, factor in GROUPS.items():
            for d, date in enumerate(dates):
                centre = np.log(level * factor * (1.02 ** (d / 12)))
                # log-normal mass per bin: the CDF at the upper edge less that at the lower
                upper = np.where(
                    np.isinf(hi),
                    1.0,
                    _normal_cdf((np.log(np.maximum(hi, 1)) - centre) / spread),
                )
                lower = np.where(
                    lo <= 0,
                    0.0,
                    _normal_cdf((np.log(np.maximum(lo, 1)) - centre) / spread),
                )
                counts = rng.poisson(SIZE[region] * 4 * (upper - lower))
                y = np.nonzero(counts)[0]
                n = counts[y]
                frames.append(
                    pl.DataFrame(
                        {
                            "date": date,
                            "region": region,
                            "group": group,
                            "amount_lo": lo[y],
                            "amount_hi": hi[y],
                            "count": n.astype(np.int64),
                            "sum_amount": n * mid[y],
                            "sum_amount_sq": n * mid[y] ** 2,
                            "sum_amount_log": n * np.log(mid[y]),
                            "sum_amount_xlog": n * mid[y] * np.log(mid[y]),
                        }
                    )
                )
    histogram = pl.concat(frames)
    return histogram


def amount_cross_section() -> pl.DataFrame:
    """Return the amount histogram of its last month, without the time axis (a cross-section)."""
    h = amount_histogram()
    return h.filter(pl.col("date") == h["date"].max()).drop("date")


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    """Return the standard normal CDF."""
    return 0.5 * (1 + np.vectorize(erf)(x / sqrt(2)))
