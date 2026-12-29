"""A page's histogram: loaded once (lazy where it can be), prepared per choice of presets and grids, selected."""

import functools
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping, MutableMapping
from typing import TypeVar

import pandas as pd
import polars as pl

from . import _core as binstats
from .spec import Distribution, Page, grids_of, labels_of, time_of

T = TypeVar("T")

#: Prepared histograms kept per page (one per combination of presets and grids).
CACHE_SIZE = 8
#: Results kept per page across its slots (``remember``): selections and series.
MEMO_SIZE = 16


def memo() -> OrderedDict:
    """Return an empty memo of a page's results, shared by its slots (``remember``)."""
    return OrderedDict()


#: One lock for every memo: the app may serve requests in threads.
_LOCK = threading.RLock()


def remember(
    found: MutableMapping,
    key: Hashable,
    compute: Callable[[], T],
    *,
    size: int = MEMO_SIZE,
) -> T:
    """Return the result kept under ``key``, else compute and keep it; the least recently used goes beyond ``size`` (an ``OrderedDict``).

    Thread-safe: the lookup and the update hold a lock; the computing does not (two
    threads may compute the same result once each).
    """
    with _LOCK:
        if key in found:
            if isinstance(found, OrderedDict):
                found.move_to_end(key)
            return found[key]
    result = compute()
    with _LOCK:
        found[key] = result
        while len(found) > size:
            found.popitem(last=False) if isinstance(found, OrderedDict) else found.pop(
                next(iter(found))
            )
    return result


def load(page: Page) -> pl.LazyFrame:
    """Return a page's histogram as a Polars ``LazyFrame`` (a pandas or eager frame is wrapped, nothing is read twice)."""
    h = page.load()
    if isinstance(h, pd.DataFrame):
        h = pl.from_pandas(h)
    return h.lazy() if isinstance(h, pl.DataFrame) else h


def periods(h: pl.DataFrame | pl.LazyFrame, page: Page) -> list[str]:
    """Return the histogram's periods, latest first, as ``YYYY-MM-DD`` (none without a time axis)."""
    if page.time is None:
        return []
    frame = h.lazy() if isinstance(h, pl.DataFrame) else h
    if page.time.name not in frame.collect_schema().names():
        return []  # a problem of the page, which ``spec.check`` reports
    dates = (
        frame.select(pl.col(page.time.name).cast(pl.Date).unique())
        .collect()
        .to_series()
        .sort(descending=True)
    )
    return [f"{d:%Y-%m-%d}" for d in dates]


def preparer(page: Page, h: pl.LazyFrame) -> Callable[[tuple, tuple], pl.DataFrame]:
    """Return a function of ``(presets, grids)`` that prepares ``h``, with a bounded cache.

    ``presets`` and ``grids`` are tuples of ``(key, choice)`` pairs. Preparing applies
    the presets, keeps the axes the page uses (summing out the others), rebins the
    interval facets to their chosen grids and collects: only the prepared histogram is
    held in memory.
    """
    time = [page.time.name] if page.time is not None else []
    content = [page.content.axis] if isinstance(page.content, Distribution) else []

    @functools.lru_cache(maxsize=CACHE_SIZE)
    def prepare(presets: tuple, grids: tuple) -> pl.DataFrame:
        prepared = h
        for key, choice in presets:
            func = page.presets[key].options[choice]
            if func is not None:
                prepared = func(prepared)
                if isinstance(
                    prepared, pd.DataFrame
                ):  # a selection that returns pandas
                    prepared = pl.from_pandas(prepared)
        prepared = binstats.project(prepared, *time, *page.facets, *content, *page.keep)
        for axis, grid in grids:
            prepared = binstats.rebin(
                prepared, axis, grids_of(page.facets[axis])[grid].edges
            )
        if isinstance(prepared, pl.LazyFrame):
            prepared = prepared.collect()
        if time:
            prepared = prepared.with_columns(pl.col(time[0]).cast(pl.Date))
        return prepared

    return prepare


def select(
    h: pl.DataFrame,
    page: Page,
    chosen: Mapping[str, list],
    *,
    skip: tuple[str, ...] = (),
) -> pl.DataFrame:
    """Keep the rows matching every facet's chosen values, except the facets in ``skip``; a category facet with every value chosen keeps every row (a value without a label, e.g. null, too)."""
    for axis, kept in chosen.items():
        facet = page.facets[axis]
        if axis in skip or (
            not facet.is_interval and set(labels_of(facet)) <= set(kept)
        ):
            continue
        if page.facets[axis].is_interval:
            # whole bins of the chosen grid, by their lower edge: binstats.filter takes
            # one range per interval axis, a selection may have gaps
            h = h.filter(pl.col(page.column(axis)).is_in(kept))
        else:
            h = binstats.filter(h, **{axis: kept})
    return h


def date(period: str) -> object:
    """Return a period (``YYYY-MM-DD``) as a date."""
    return pd.Timestamp(period).date()


def in_period(h: pl.DataFrame, page: Page, period: str | None) -> pl.DataFrame:
    """Return the rows of one period (``YYYY-MM-DD``); without a time axis, every row."""
    if page.time is None or not period:
        return h
    return h.filter(pl.col(page.time.name) == date(period))


def latest(h: pl.DataFrame, page: Page) -> object:
    """Return the latest period of a prepared histogram (None without a time axis)."""
    return (
        h[page.time.name].max() if page.time is not None and not h.is_empty() else None
    )


def facet_counts(
    h: pl.DataFrame, page: Page, chosen: Mapping[str, list]
) -> tuple[dict, object]:
    """Return each facet's weight per value in the latest period, under the other facets, and the period."""
    period = latest(h, page)
    if period is not None:
        # a latest period: the page has a time axis
        h = h.filter(pl.col(time_of(page).name) == period)
    counts = {}
    for axis in page.facets:
        column = page.column(axis)
        sums = (
            select(h, page, chosen, skip=(axis,))
            .group_by(column)
            .agg(pl.col(page.weight).sum())
        )
        counts[axis] = dict(
            zip(sums[column].to_list(), sums[page.weight].to_list(), strict=True)
        )
    return counts, period
