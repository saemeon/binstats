"""The demo's pages: one description per synthetic histogram, drawn by ``binstats.viz``."""

import pandas as pd
import synthetic

import binstats
from binstats.viz import (
    Band,
    Contributions,
    Distribution,
    Facet,
    Flows,
    Grid,
    MapSpec,
    Measures,
    Page,
    TimeAxis,
    statistics,
)

INF = float("inf")


def grid(edges: tuple[float, ...], labels: dict | None = None) -> Grid:
    """Return a grid of ``edges``, labelled by ``labels`` or by binstats' interval labels."""
    labels = (
        labels
        if labels is not None
        else dict(zip(edges[:-1], binstats.labels(edges), strict=True))
    )
    return Grid(tuple(edges), labels)


def seasonal_adjustment(
    frame: pd.DataFrame, value: str, *, additive: bool
) -> pd.DataFrame:
    """Add ``<value>_sa``: the series less one factor per calendar month, taken over the years.

    The factor of a month is the median (``additive``: the mean, so adjusted parts add up
    to the adjusted total) of its deviations from the series' mean, centred on 0. A series
    shorter than 24 months or with a gap raises ``ValueError`` (it stays raw).
    """
    dates = pd.to_datetime(frame["date"])
    months = dates.dt.year * 12 + dates.dt.month
    if not (months.diff().iloc[1:] == 1).all() or frame[value].count() < 24:
        msg = f"{value}: not 24+ consecutive months"
        raise ValueError(msg)
    x = frame[value]
    factors = (
        (x - x.mean()).groupby(dates.dt.month).agg("mean" if additive else "median")
    )
    adjusted = frame.assign(
        **{f"{value}_sa": x - dates.dt.month.map(factors - factors.mean())}
    )
    return adjusted


#: Shares of trains that arrive early, on time and late.
PUNCTUALITY = {
    "early": Band("Share early", -INF, 0.0),
    "on_time": Band("Share on time (under 6 minutes)", 0.0, 6.0),
    "late": Band("Share late", 6.0, INF),
}
TRIP_CLASSES = grid(synthetic.TRIP_CLASSES)

DELAYS = Page(
    name="delays",
    path="/",
    title="Train delays",
    about="Synthetic data: arrival delays of trains by region, region of departure and length of the trip.",
    load=synthetic.delay_histogram,
    unit="trains",
    seasonal_adjustment=seasonal_adjustment,
    facets={
        "region": Facet("Region", labels=synthetic.names(), closed=True),
        "origin": Facet("Region of departure", labels=synthetic.names(), closed=True),
        "trip": Facet("Trip in km", grids={"trip classes": TRIP_CLASSES}),
    },
    map=MapSpec(axis="region", geography=synthetic.geography()),
    flows=Flows(origin="origin", destination="region"),
    content=Distribution(
        axis="delay",
        axis_label="delay in minutes",
        format=".1f",
        bins=tuple(synthetic.DELAY_EDGES),
        bin_width="2 minutes",
        display_range=(-10.0, 50.0),
        statistics={"mean": statistics.average("delay", "Mean")},
        bands=PUNCTUALITY,
        share_edges=synthetic.DELAY_BANDS,
        level="trip",
    ),
)

POWER = Page(
    name="power",
    path="/power",
    title="Power output by source",
    about="Synthetic data: the yearly change of the power output, split into its sources, by region.",
    load=synthetic.power_histogram,
    unit="power plants",
    seasonal_adjustment=seasonal_adjustment,
    keep=("source",),
    facets={"region": Facet("Region", labels=synthetic.names(), closed=True)},
    by=("region",),
    views={"chart": "groups"},
    content=Contributions(
        func=synthetic.contributions,
        parts=synthetic.PARTS,
        title="Growth of the power output",
        measures=Measures(
            "sum_n_t", "sum_n_b", "sum_output_t", "sum_output_b", label="output"
        ),
    ),
)


def _ride_page(
    name: str, path: str, title: str, load: callable, *, time: object
) -> Page:
    """Return a page of ride distances (over time, or a cross-section without ``time``)."""
    page = Page(
        name=name,
        path=path,
        title=title,
        about="Synthetic data: distances of bike rides with stored sums, squares and logs.",
        load=load,
        unit="rides",
        time=time,
        facets={
            "region": Facet("Region", labels=synthetic.names(), closed=True),
            "bike": Facet("Bike", labels={b: b.capitalize() for b in synthetic.BIKES}),
        },
        by=("bike",),
        map=MapSpec(axis="region", geography=synthetic.geography()),
        content=Distribution(
            axis="distance",
            axis_label="distance in km",
            format=".2f",
            bin_width="250 m",
            display_range=(0.0, 12.0),
            statistics={
                "mean": statistics.average("distance", "Mean"),
                "std": statistics.std("distance"),
                "gini": statistics.gini(),
                "theil": statistics.theil("distance"),
                "p90_p10": statistics.quantile_ratio(0.9, 0.1),
                "lskew": statistics.l_skewness(),
            },
            # weighted by the distance: where the kilometres are, not where the rides are
            weights={"sum_distance": "distance"},
            bands={
                "short": Band("Share under 1 km", 0.0, 1.0),
                "middle": Band("Share 1 to 5 km", 1.0, 5.0),
                "long": Band("Share 5 km and more", 5.0, INF),
            },
        ),
    )
    return page


RIDES = _ride_page(
    "rides", "/rides", "Bike rides", synthetic.ride_histogram, time=TimeAxis()
)
RIDES_CROSS_SECTION = _ride_page(
    "rides_cross_section",
    "/rides/cross-section",
    "Bike rides, one month",
    synthetic.ride_cross_section,
    time=None,
)

PAGES = [DELAYS, POWER, RIDES, RIDES_CROSS_SECTION]
