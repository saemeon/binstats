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


#: Shares below, in and above the zero band.
ZERO_BANDS = {
    "down": Band("Share falling", -INF, -synthetic.ZERO_TOL),
    "zero": Band("Share unchanged", -synthetic.ZERO_TOL, synthetic.ZERO_TOL),
    "up": Band("Share rising", synthetic.ZERO_TOL, INF),
}
SIZE_CLASSES = grid(synthetic.SIZE_CLASSES)

GROWTH = Page(
    name="growth",
    path="/",
    title="Growth by region",
    about="Synthetic data: yearly growth by region, region of origin and size class.",
    load=synthetic.growth_histogram,
    unit="units",
    seasonal_adjustment=seasonal_adjustment,
    facets={
        "region": Facet("Region", labels=synthetic.names(), closed=True),
        "origin": Facet("Region of origin", labels=synthetic.names(), closed=True),
        "size": Facet("Size class", grids={"size classes": SIZE_CLASSES}),
    },
    map=MapSpec(axis="region", geography=synthetic.geography()),
    flows=Flows(origin="origin", destination="region"),
    content=Distribution(
        axis="growth",
        axis_label="yearly growth",
        bins=tuple(synthetic.GROWTH_EDGES),
        bin_width="0.5 pp",
        display_range=(-0.05, 0.10),
        statistics={"mean": statistics.average("growth", "Mean")},
        bands=ZERO_BANDS,
        share_edges=synthetic.GROWTH_BANDS,
        level="size",
    ),
)

STOCK = Page(
    name="stock",
    path="/stock",
    title="Contributions by region",
    about="Synthetic data: the yearly change of a total, split into its parts, by region.",
    load=synthetic.stock_histogram,
    unit="units",
    seasonal_adjustment=seasonal_adjustment,
    keep=("class",),
    facets={"region": Facet("Region", labels=synthetic.names(), closed=True)},
    by=("region",),
    views={"chart": "groups"},
    content=Contributions(
        func=synthetic.contributions,
        parts=synthetic.PARTS,
        title="Growth of the total",
        measures=Measures(
            "sum_n_t", "sum_n_b", "sum_total_t", "sum_total_b", label="total"
        ),
    ),
)


def _amount_page(
    name: str, path: str, title: str, load: callable, *, time: object
) -> Page:
    """Return a page of positive amounts (over time, or a cross-section without ``time``)."""
    page = Page(
        name=name,
        path=path,
        title=title,
        about="Synthetic data: positive amounts with stored sums, squares and logs.",
        load=load,
        unit="units",
        time=time,
        facets={
            "region": Facet("Region", labels=synthetic.names(), closed=True),
            "group": Facet("Group", labels={g: g for g in synthetic.GROUPS}),
        },
        by=("group",),
        map=MapSpec(axis="region", geography=synthetic.geography()),
        content=Distribution(
            axis="amount",
            axis_label="amount",
            format=",.0f",
            bin_width="500",
            display_range=(0.0, 15000.0),
            statistics={
                "mean": statistics.average("amount", "Mean"),
                "std": statistics.std("amount"),
                "gini": statistics.gini(),
                "theil": statistics.theil("amount"),
                "p90_p10": statistics.quantile_ratio(0.9, 0.1),
                "lskew": statistics.l_skewness(),
            },
            # weighted by the amount: where the amount is, not where the units are
            weights={"sum_amount": "amount"},
            bands={
                "low": Band("Share below 4'000", 0.0, 4000.0),
                "middle": Band("Share 4'000 to 8'000", 4000.0, 8000.0),
                "high": Band("Share above 8'000", 8000.0, INF),
            },
        ),
    )
    return page


AMOUNTS = _amount_page(
    "amounts", "/amounts", "Amounts", synthetic.amount_histogram, time=TimeAxis()
)
AMOUNTS_CROSS_SECTION = _amount_page(
    "amounts_cross_section",
    "/amounts/cross-section",
    "Amounts, one month",
    synthetic.amount_cross_section,
    time=None,
)

PAGES = [GROWTH, STOCK, AMOUNTS, AMOUNTS_CROSS_SECTION]
