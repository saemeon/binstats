"""Synthetic histograms and a synthetic map, to try the viewer on (not data).

Three histograms over twelve regions laid out on a grid of squares:

- ``delay_histogram``: arrival delays of trains in minutes by date, region, region of
  departure and distance of the trip; right-skewed, longer in winter and on long trips,
  with one bad year;
- ``power_histogram``: power plants and their output, now and a year earlier, by date,
  region and source, for the contributions to the output's change;
- ``ride_histogram``: distances of bike rides in km by date, region and kind of bike,
  log-normal, with the sums of the distance, its square, log and x log x.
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
#: Bins of the delay: 2 minutes wide from 10 early to 50 late, open ends.
DELAY_EDGES = [-np.inf, *np.arange(-10.0, 51.0, 2.0), np.inf]
#: Bands of the delay for the share charts.
DELAY_BANDS = (-np.inf, -4.0, 0.0, 4.0, 10.0, 20.0, 30.0, np.inf)
#: Trip distances in km: edges and their shares of the trains.
TRIP_CLASSES = (0.0, 25.0, 80.0, 200.0, 450.0, np.inf)
TRIP_SHARES = (0.38, 0.27, 0.19, 0.11, 0.05)
#: Bins of the ride distance: 250 m wide up to 12 km, open above.
RIDE_EDGES = [*np.arange(0.0, 12.01, 0.25), np.inf]
#: Kinds of bike: their distance relative to the region's, and their share of the rides
#: at the start and at the end.
BIKES = {
    "city": (1.0, 0.65, 0.45),
    "electric": (1.7, 0.20, 0.42),
    "cargo": (0.6, 0.15, 0.13),
}
#: Power sources: plants per unit of a region's size, output per plant, and the yearly
#: growth of both.
SOURCES = {
    "wind": (0.10, 900.0, 0.06, 0.02),
    "solar": (0.45, 90.0, 0.15, 0.01),
    "hydro": (0.05, 1400.0, 0.0, -0.01),
    "gas": (0.03, 2100.0, -0.07, -0.03),
}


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
def delay_histogram(*, seed: int = 0) -> pl.DataFrame:
    """Return the delay histogram: date, region, origin, trip, delay; count, sum_delay."""
    rng = np.random.default_rng(seed)
    dates = pl.date_range(pl.date(2022, 1, 1), pl.date(2025, 12, 1), "1mo", eager=True)
    lo, hi = np.array(DELAY_EDGES[:-1]), np.array(DELAY_EDGES[1:])
    mid = np.clip((lo + hi) / 2, -12.0, 58.0)
    middle = centres()
    frames = []
    for region in TILES:
        typical, width = rng.normal(2.5, 1.4), rng.uniform(3.0, 5.5)
        # origin: the region itself for most, the three nearest regions for the rest
        nearest = sorted(
            TILES, key=lambda k: np.hypot(*np.subtract(middle[k], middle[region]))
        )[1:4]
        origins = [region, *nearest]
        origin_shares = np.array([0.55, 0.22, 0.15, 0.08])
        for date in dates:
            winter = 0.5 * (1 + np.cos(2 * np.pi * (date.month - 1) / 12))
            bad_year = 1.0 if date.year == 2024 else 0.0
            for t, trip_share in enumerate(TRIP_SHARES):
                mode = typical + 0.7 * t + 1.5 * winter + 2.0 * bad_year
                scale = width * (1 + 0.12 * t + 0.25 * winter + 0.35 * bad_year)
                below = np.exp(-np.exp(-(np.array(DELAY_EDGES) - mode) / scale))
                shares = np.diff(below)  # a Gumbel distribution: a long right tail
                expected = (
                    SIZE[region] * 40 * trip_share * np.outer(origin_shares, shares)
                )
                counts = rng.poisson(expected)
                o, y = np.nonzero(counts)
                frames.append(
                    pl.DataFrame(
                        {
                            "date": date,
                            "region": region,
                            "origin": np.array(origins)[o],
                            "trip_lo": TRIP_CLASSES[t],
                            "trip_hi": TRIP_CLASSES[t + 1],
                            "delay_lo": lo[y],
                            "delay_hi": hi[y],
                            "count": counts[o, y].astype(np.int64),
                            "sum_delay": counts[o, y] * mid[y],
                        }
                    )
                )
    histogram = pl.concat(frames)
    return histogram


@functools.cache
def power_histogram(*, seed: int = 1) -> pl.DataFrame:
    """Return power plants and output by date, region and source, now and a year earlier.

    ``sum_n_t`` / ``sum_n_b``: plants now and a year earlier; ``sum_output_t`` /
    ``sum_output_b``: their output; ``count``: the plants now.
    """
    rng = np.random.default_rng(seed)
    dates = pl.date_range(pl.date(2023, 1, 1), pl.date(2025, 12, 1), "1mo", eager=True)
    rows = []
    for region in TILES:
        for source, (plants, output, more, better) in SOURCES.items():
            mix = rng.uniform(0.5, 1.5)
            for d, date in enumerate(dates):
                before = max(
                    1, round(SIZE[region] * plants * mix * (1 + more) ** (d / 12))
                )
                now = max(1, round(before * (1 + more + rng.normal(0, 0.02))))
                weather = rng.normal(0, 0.05)
                rows.append(
                    (
                        date, region, source, now, float(now), float(before),
                        now * output * (1 + better + weather), before * output,
                    )
                )  # fmt: skip
    columns = [
        "date", "region", "source", "count", "sum_n_t", "sum_n_b",
        "sum_output_t", "sum_output_b",
    ]  # fmt: skip
    histogram = pl.DataFrame(rows, schema=columns, orient="row")
    return histogram


#: The sources as parts of the output's change, in drawing order.
PARTS = {"wind": "Wind", "solar": "Solar", "hydro": "Hydro", "gas": "Gas"}


def contributions(h: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """Return each source's contribution to the yearly change of the output, per date and group of ``keys``.

    Fractions of the date's output a year earlier over the whole histogram passed, so
    the parts of all groups of a date add up to the growth of its output.
    """
    base = h.group_by("date").agg(base=pl.col("sum_output_b").sum())
    table = (
        h.group_by("date", *keys, part=pl.col("source"))
        .agg(change=pl.col("sum_output_t").sum() - pl.col("sum_output_b").sum())
        .join(base, on="date")
        .select("date", *keys, "part", contribution=pl.col("change") / pl.col("base"))
        .sort("date", *keys, "part")
    )
    return table


@functools.cache
def ride_histogram(*, seed: int = 2) -> pl.DataFrame:
    """Return the ride histogram: date, region, bike, distance; count and the sums of the distance, its square, log and x log x.

    Electric bikes ride further and gain share, so the mix of bikes moves the overall
    distance; the stored sums allow exact means, variances and Theil indices.
    """
    rng = np.random.default_rng(seed)
    dates = pl.date_range(pl.date(2024, 1, 1), pl.date(2025, 12, 1), "1mo", eager=True)
    lo, hi = np.array(RIDE_EDGES[:-1]), np.array(RIDE_EDGES[1:])
    mid = np.where(np.isinf(hi), lo * 1.25, (lo + hi) / 2)
    frames = []
    for region in TILES:
        level, spread = 2.4 * rng.normal(1, 0.12), rng.uniform(0.5, 0.75)
        for bike, (factor, first, last) in BIKES.items():
            for d, date in enumerate(dates):
                summer = 0.5 * (1 - np.cos(2 * np.pi * (date.month - 1) / 12))
                share = first + (last - first) * d / (len(dates) - 1)
                centre = np.log(level * factor * (1 + 0.25 * summer))
                # log-normal mass per bin: the CDF at the upper edge less that at the lower
                upper = np.where(
                    np.isinf(hi),
                    1.0,
                    _normal_cdf((np.log(np.maximum(hi, 1e-9)) - centre) / spread),
                )
                lower = np.where(
                    lo <= 0,
                    0.0,
                    _normal_cdf((np.log(np.maximum(lo, 1e-9)) - centre) / spread),
                )
                rides = SIZE[region] * 12 * share * (1 + summer)
                counts = rng.poisson(rides * (upper - lower))
                y = np.nonzero(counts)[0]
                n = counts[y]
                frames.append(
                    pl.DataFrame(
                        {
                            "date": date,
                            "region": region,
                            "bike": bike,
                            "distance_lo": lo[y],
                            "distance_hi": hi[y],
                            "count": n.astype(np.int64),
                            "sum_distance": n * mid[y],
                            "sum_distance_sq": n * mid[y] ** 2,
                            "sum_distance_log": n * np.log(mid[y]),
                            "sum_distance_xlog": n * mid[y] * np.log(mid[y]),
                        }
                    )
                )
    histogram = pl.concat(frames)
    return histogram


def ride_cross_section() -> pl.DataFrame:
    """Return the ride histogram of its last month, without the time axis (a cross-section)."""
    h = ride_histogram()
    return h.filter(pl.col("date") == h["date"].max()).drop("date")


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    """Return the standard normal CDF."""
    return 0.5 * (1 + np.vectorize(erf)(x / sqrt(2)))
