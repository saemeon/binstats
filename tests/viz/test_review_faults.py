"""Regression tests of the viewer's faults found in the review of 2026-12-29; expected values by hand."""

import datetime

import pandas as pd
import polars as pl
import pytest

pytest.importorskip("dash")

from binstats import viz
from binstats.viz import comparers, compute, data, figures, views

REF = pd.DateOffset(months=1)
JAN, FEB = datetime.date(2025, 1, 31), datetime.date(2025, 2, 28)


def _page(h, *, name="date", **content):
    return viz.Page(
        name="Trains",
        path="/",
        title="Train delays",
        unit="trains",
        load=lambda: h,
        time=viz.TimeAxis(name, ref=REF, ref_label="a month before"),
        facets={"line": viz.Facet("Line", {"a": "A", "b": "B", "c": "C"})},
        content=viz.Distribution("delay", "delay", format=".0f", **content),
    )


def _hist(rows):
    names = ["date", "line", "delay_lo", "delay_hi", "count", "sum_delay"]
    return pl.DataFrame(rows, schema=names, orient="row")


def test_the_change_counts_a_group_that_is_gone_and_one_that_is_new():
    h = _hist(
        [
            (JAN, "a", 0.0, 10.0, 5, 5.0),
            (JAN, "b", 0.0, 10.0, 7, 7.0),
            (FEB, "a", 0.0, 10.0, 6, 6.0),
            (FEB, "c", 0.0, 10.0, 2, 2.0),
        ]
    )
    page = _page(h, min_count=1, statistics={"sum": viz.statistics.total()})
    table, gap = compute.contributions_by_group(
        h, page, "sum", "line", {}, {}, of="change"
    )
    found = dict(table.select("series", "contribution").iter_rows())
    # a: 6 - 5, b: 0 - 7, c: 2 - 0; the total goes from 12 to 8
    assert found == {"A": 1.0, "B": -7.0, "C": 2.0}
    assert gap == 0.0


def test_a_weekly_series_is_not_multiplied_by_its_reference():
    weeks = [datetime.date(2025, 1, 6) + datetime.timedelta(7 * i) for i in range(9)]
    table = pl.DataFrame({"date": weeks, "value": [float(i) for i in range(9)]})
    # by day; the week of 3 March has one a month before, 3 February
    out = comparers.lagged(table, "date", [], REF)
    assert out.rows() == [(datetime.date(2025, 3, 3), 4.0)]
    four = comparers.lagged(table, "date", [], pd.DateOffset(weeks=4)).sort("date")
    assert four["ref"].to_list() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_month_ends_match_the_month_before():
    table = pl.DataFrame({"date": [JAN, FEB], "value": [3.0, 5.0]})
    out = comparers.lagged(table, "date", [], REF)
    assert out.rows() == [(FEB, 3.0)]


@pytest.mark.parametrize(("tail", "highest"), [(None, 10.0), ("minmax", 20.0)])
def test_the_fan_closes_an_open_bin_as_the_page_says(tail, highest):
    # 80 of 100 in [0, 10), 20 above and up to 30: the 90% quantile is 10 + 20 * 10/20
    h = _hist(
        [(JAN, "a", 0.0, 10.0, 80, 400.0), (JAN, "a", 10.0, float("inf"), 20, 400.0)]
    ).with_columns(min_delay=pl.lit(0.0), max_delay=pl.lit(30.0))
    fan = compute.fan_table(h, _page(h, tail=tail), quantiles="deciles")
    assert fan["value"].max() == pytest.approx(highest)


@pytest.mark.parametrize(
    ("fmt", "text"), [(".1%", "12.3%"), ("~s", "0.1234"), ("$,.0f", "0.1234")]
)
def test_a_number_format_python_does_not_know_is_no_failure(fmt, text):
    assert figures.text(0.1234, fmt) == text


def test_shares_around_zero_need_values_on_both_sides():
    rows = [(JAN, "a", 0.0, 10.0, 1, 5.0)]
    late = _page(_hist(rows))
    both = _hist([*rows, (JAN, "a", -10.0, 0.0, 1, -5.0)])
    assert "around_zero" not in views.facts(late, late.load())
    assert "around_zero" in views.facts(late, both)
    assert "around_zero" in views.VIEWS["chart"]["diverging"].needs


def test_a_missing_time_axis_is_named_with_the_other_problems():
    h = _hist([(JAN, "a", 0.0, 10.0, 1, 5.0)])
    page = _page(h, name="month")
    assert data.periods(h, page) == []
    with pytest.raises(viz.PageError, match="no time axis 'month'"):
        viz.build([page], "Trains")
