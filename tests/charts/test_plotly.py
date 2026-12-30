"""Tests for the plotly charts of binstats.charts: the same tables as the matplotlib ones."""

import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from binstats import charts
from binstats.charts.fan import fan_table
from binstats.charts.heatmap import heatmap_table
from binstats.charts.ridge import ridge_table
from binstats.charts.shares import shares_table

pytest.importorskip("plotly")

MONTHS = [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-01")]
FAN = {m: ([0.1, 0.5, 0.9], [1.0 + i, 2.0 + i, 4.0 + i]) for i, m in enumerate(MONTHS)}
EDGES = [-np.inf, 0.0, 10.0, np.inf]
SHARES = {MONTHS[0]: (EDGES, [0.2, 0.5, 0.3]), MONTHS[1]: (EDGES, [0.1, 0.6, 0.3])}
CELLS = {m: ([0.0, 1.0, 2.0], [0.25, 0.75]) for m in MONTHS}
CURVES = {"2024": ([0.0, 1.0, 2.0], [0.0, 1.0, 0.0]), "2025": ([0.0, 1.0, 2.0], [0.0, 2.0, 0.0])}  # fmt: skip
TABLES = {"fan": fan_table, "shares": shares_table, "heatmap": heatmap_table, "ridge": ridge_table}  # fmt: skip
KINDS = {"fan": FAN, "shares": SHARES, "heatmap": CELLS, "ridge": CURVES}


@pytest.mark.parametrize("kind", KINDS)
def test_a_mapping_and_its_table_give_the_same_figure(kind):
    draw, table = getattr(charts, f"plotly_{kind}"), TABLES[kind]
    assert draw(KINDS[kind]) == draw(table(KINDS[kind]))


def test_the_fan_fills_the_band_between_its_quantiles():
    figure = charts.plotly_fan(FAN)
    filled = [i for i, t in enumerate(figure.data) if t.fill == "tonexty"]
    assert len(filled) == 1
    lower, upper = figure.data[filled[0] - 1], figure.data[filled[0]]
    assert (list(lower.y), list(upper.y)) == ([1.0, 2.0], [4.0, 5.0])
    assert list(figure.data[-1].y) == [2.0, 3.0]  # the median, on top
    assert list(upper.x) == [m.to_pydatetime() for m in MONTHS]


def test_shares_stack_to_one_and_a_bar_covers_most_of_its_month():
    figure = charts.plotly_shares(SHARES)
    assert [t.name for t in figure.data] == ["< 0", "0 to 10", "≥ 10"]
    tops = [b + y for b, y in zip(figure.data[-1].base, figure.data[-1].y, strict=True)]
    assert tops == pytest.approx([1.0, 1.0])
    # 0.8 of January, in milliseconds
    assert figure.data[0].width[0] == pytest.approx(0.8 * 31 * 24 * 3600 * 1000)


def test_shares_diverge_at_a_pivot():
    figure = charts.plotly_shares(SHARES, pivot=0.0)
    below = next(t for t in figure.data if t.name == "< 0")
    ends = [b + y for b, y in zip(below.base, below.y, strict=True)]
    assert min(*below.base, *ends) == pytest.approx(-0.2)


def test_groups_with_their_own_colours_get_legend_entries_each():
    data = {(m, g): SHARES[m] for m in MONTHS for g in ("North", "South")}
    colors = {"North": ["red", "white", "blue"], "South": ["pink", "gray", "green"]}
    names = [t.name for t in charts.plotly_shares(data, colors=colors).data]
    assert sorted(names) == sorted(
        f"{g}: {b}" for g in colors for b in ("< 0", "0 to 10", "≥ 10")
    )


def test_the_heatmaps_opacity_is_the_density():
    figure = charts.plotly_heatmap(CELLS)
    opacity = [float(t.marker.color[0].rstrip(")").split(",")[-1]) for t in figure.data]
    # shares of 0.25 and 0.75 in cells as wide: a third of the largest, and the largest
    assert opacity == pytest.approx([1 / 3, 1.0], abs=0.005)


def test_ridges_rise_from_their_baselines_newest_at_the_bottom():
    figure = charts.plotly_ridge(CURVES)
    ticks = dict(
        zip(figure.layout.yaxis.ticktext, figure.layout.yaxis.tickvals, strict=True)
    )
    assert ticks["2025"] < ticks["2024"]
    peaks = [
        max(t.y) - ticks[t.hovertemplate[:4]] for t in figure.data if t.fill is not None
    ]
    assert peaks[1] == pytest.approx(2 * peaks[0])  # 2024 first, one common scale


def test_the_values_format():
    assert charts.plotly_fan(FAN, percent=True).layout.yaxis.tickformat == ".1%"
    assert charts.plotly_fan(FAN).layout.yaxis.tickformat is None
    figure = charts.plotly_ridge(CURVES, value_fmt=",.0f")
    assert figure.layout.xaxis.tickformat == ",.0f"


def test_categories_name_the_x_ticks():
    data = {"North": FAN[MONTHS[0]], "South": FAN[MONTHS[1]]}
    axis = charts.plotly_fan(data).layout.xaxis
    assert list(axis.ticktext) == ["North", "South"]
    assert list(axis.tickvals) == [0, 1]


def test_the_charts_need_plotly_only_when_a_plotly_chart_is_drawn():
    code = "import sys; import binstats.charts; print('plotly' in sys.modules, 'dash' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["False", "False"]


@pytest.mark.parametrize("kind", ["fan", "ridge"])
def test_a_few_points_are_joined_without_markers(kind):
    # plotly adds markers to a line of fewer than 20 points unless told not to
    figure = getattr(charts, f"plotly_{kind}")(KINDS[kind])
    assert {t.mode for t in figure.data} == {"lines"}
