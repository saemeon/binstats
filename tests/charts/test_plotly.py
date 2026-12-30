"""Tests for the plotly charts of binstats.charts: the same tables as the matplotlib ones."""

import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from binstats import charts

pytest.importorskip("plotly")

MONTHS = [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-01")]
FAN = {m: ([0.1, 0.5, 0.9], [1.0 + i, 2.0 + i, 4.0 + i]) for i, m in enumerate(MONTHS)}
EDGES = [-np.inf, 0.0, 10.0, np.inf]
SHARES = {MONTHS[0]: (EDGES, [0.2, 0.5, 0.3]), MONTHS[1]: (EDGES, [0.1, 0.6, 0.3])}
CELLS = {m: ([0.0, 1.0, 2.0], [0.25, 0.75]) for m in MONTHS}
CURVES = {"2024": ([0.0, 1.0, 2.0], [0.0, 1.0, 0.0]), "2025": ([0.0, 1.0, 2.0], [0.0, 2.0, 0.0])}  # fmt: skip
KINDS = {"fan": FAN, "shares": SHARES, "heatmap": CELLS, "ridge": CURVES}


def test_the_fan_fills_the_band_between_its_quantiles():
    figure = charts.plotly_fan(FAN, value_fmt=".1f")
    lower, upper, median = figure.data
    assert (list(lower.y), list(upper.y)) == ([1.0, 2.0], [4.0, 5.0])
    assert upper.fill == "tonexty"
    assert list(median.y) == [2.0, 3.0]
    assert [str(x)[:10] for x in median.x] == ["2025-01-01", "2025-02-01"]
    # each line answers to the mouse with its level
    for line, level in zip(figure.data, ("10%", "90%", "50%"), strict=True):
        assert line.hovertemplate == f"%{{x}}: %{{y:.1f}}<extra>{level}</extra>"


def test_the_bands_have_the_names_and_the_look_of_the_matplotlib_fan():
    figure = charts.plotly_fan(FAN, color="red", alpha=0.4)
    shown = [t.name for t in figure.data if t.showlegend]
    assert shown == ["10-90%", "median"]
    assert figure.data[1].fillcolor == "rgba(255, 0, 0, 0.4)"


def test_the_median_alone_is_a_line():
    (line,) = charts.plotly_fan({m: ([0.5], [i]) for i, m in enumerate(MONTHS)}).data
    assert (line.name, line.mode, list(line.y)) == ("median", "lines", [0, 1])


def test_the_mouse_reads_the_shares():
    middle = charts.plotly_shares(SHARES).data[1]
    assert middle.name == "0 to 10"
    assert list(middle.text) == [0.5, 0.6]
    assert middle.hovertemplate == "%{x}: %{text:.1%}<extra>0 to 10</extra>"


def test_a_centred_pivot_bin_is_half_above_and_half_below_and_read_whole():
    figure = charts.plotly_shares(SHARES, pivot=5.0, pivot_side="center")
    halves = [t for t in figure.data if t.name == "0 to 10"]
    assert [list(t.y) for t in halves] == [[0.25, 0.3], [-0.25, -0.3]]
    assert [list(t.text) for t in halves] == [[0.5, 0.6], [0.5, 0.6]]
    assert [t.showlegend for t in halves] == [True, False]


def test_groups_stand_side_by_side_around_their_period():
    data = {(m, g): SHARES[m] for m in MONTHS for g in ("North", "South")}
    north, _, _, south, *_ = charts.plotly_shares(data).data
    for bars in (north, south):  # the mouse shows the period, not a shifted date
        assert [str(x)[:19] for x in bars.x] == [
            "2025-01-01T00:00:00",
            "2025-02-01T00:00:00",
        ]
    day = 24 * 3600 * 1000
    # 0.8 of January in two places of 12.4 days, of which 0.15 is a gap
    assert north.offset[0] == pytest.approx(-12.4 * day)
    assert south.offset[0] == pytest.approx(0)
    assert south.width[0] == pytest.approx(0.85 * 12.4 * day)


def test_a_figure_has_a_title_and_the_width_of_its_page():
    for kind, data in KINDS.items():
        layout = getattr(charts, f"plotly_{kind}")(data, title="A title").layout
        assert layout.title.text == "A title"
        assert layout.width is None


def test_shares_stack_to_one_and_a_bar_covers_most_of_its_month():
    figure = charts.plotly_shares(SHARES)
    assert [t.name for t in figure.data] == ["< 0", "0 to 10", "≥ 10"]
    assert np.sum([t.y for t in figure.data], axis=0) == pytest.approx([1.0, 1.0])
    assert figure.layout.barmode == "relative"
    # 0.8 of January, in milliseconds
    assert figure.data[0].width[0] == pytest.approx(0.8 * 31 * 24 * 3600 * 1000)


def test_shares_diverge_at_a_pivot():
    figure = charts.plotly_shares(SHARES, pivot=0.0)
    below = {t.name for t in figure.data if min(t.y) < 0}
    assert below == {"< 0"}
    assert list(next(t for t in figure.data if t.name == "< 0").y) == [-0.2, -0.1]


def test_groups_with_their_own_colours_get_legend_entries_each():
    data = {(m, g): SHARES[m] for m in MONTHS for g in ("North", "South")}
    colors = {"North": ["red", "white", "blue"], "South": ["pink", "gray", "green"]}
    names = [t.name for t in charts.plotly_shares(data, colors=colors).data]
    assert sorted(names) == sorted(
        f"{g}: {b}" for g in colors for b in ("< 0", "0 to 10", "≥ 10")
    )


def test_the_heatmaps_colour_is_the_density():
    # a bin twice as wide with the same share is half as dark
    wide = {m: ([0.0, 1.0, 3.0], [0.5, 0.5]) for m in MONTHS}
    (cells,) = charts.plotly_heatmap(wide).data
    assert np.array(cells.z).tolist() == [[0.5, 0.5], [0.25, 0.25]]
    assert (cells.zmin, cells.zmax) == (0, 0.5)
    assert list(cells.y) == [0.0, 1.0, 3.0]
    # the mouse reads the share
    assert np.array(cells.text).tolist() == [[0.5, 0.5], [0.5, 0.5]]
    assert cells.customdata[1][0] == "1 to 3"


def test_a_gap_between_the_bins_of_a_heatmap_stays_empty():
    gap = {m: ([[0.0, 1.0], [2.0, 3.0]], [0.5, 0.5]) for m in MONTHS}
    (cells,) = charts.plotly_heatmap(gap).data
    assert np.isnan(np.array(cells.z, dtype=float)).all(axis=1).tolist() == [
        False,
        True,
        False,
    ]


@pytest.mark.parametrize("direction", ["up", "down"])
def test_ridges_rise_from_their_baselines_newest_at_the_bottom(direction):
    figure = charts.plotly_ridge(CURVES, direction=direction)
    axis = figure.layout.yaxis
    ticks = dict(zip(axis.ticktext, axis.tickvals, strict=True))
    assert ticks["2025"] < ticks["2024"]
    rise = {
        t.customdata[0]: max(np.array(t.y) - ticks[t.customdata[0]], key=abs)
        for t in figure.data
        if t.fill
    }
    assert rise["2025"] == pytest.approx(2 * rise["2024"])  # one common scale
    assert (rise["2025"] > 0) == (direction == "up")


def test_ridges_of_groups_have_their_colours_and_one_legend_entry_each():
    data = {(y, g): c for y, c in CURVES.items() for g in ("a", "b")}
    figure = charts.plotly_ridge(data, colors={"a": "red", "b": "blue"})
    # without the opacity, which mplchartkit chooses
    shown = [
        (t.name, t.fillcolor.rsplit(",", 1)[0]) for t in figure.data if t.showlegend
    ]
    assert shown == [("a", "rgba(255, 0, 0"), ("b", "rgba(0, 0, 255")]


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


@pytest.mark.parametrize("kind", KINDS)
def test_the_programs_matplotlib_style_does_not_change_the_figure(kind):
    # e.g. a house style with other margins and colours
    draw = getattr(charts, f"plotly_{kind}")
    expected = draw(KINDS[kind]).to_json()
    style = {
        "axes.xmargin": 0,
        "axes.ymargin": 0,
        "axes.autolimit_mode": "round_numbers",
        "font.size": 20,
    }
    with matplotlib.rc_context(style):
        assert draw(KINDS[kind]).to_json() == expected
