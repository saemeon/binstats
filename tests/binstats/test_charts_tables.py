"""The bridge from histograms to binstats.charts: the numbers of _chart_numbers and what the charts draw of them.

``tests/charts`` tests the charts themselves; these test what a histogram gives them.
"""

import inspect
import itertools

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.dates import date2num

import binstats
from binstats import _chart_numbers, charts
from binstats.charts import (
    plot_fan,
    plot_heatmap,
    plot_ridge,
    plot_shares,
)
from binstats.charts._common import check_coords, split_options

from .conftest import ZERO_TOL


def test_binstats_imports_charts_only_inside_its_functions():
    """Binstats loads without binstats.charts; _chart_numbers imports it late."""
    import ast
    from pathlib import Path

    import binstats

    tree = ast.parse((Path(binstats.__file__).parent / "_chart_numbers.py").read_text())
    top = {n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
    assert not any("charts" in m for m in top)


def _hist(d):
    """Turn a dist-frame fixture into a histogram with the value axis ``x``."""
    return d.rename(
        columns={"time": "date", "lo": "x_lo", "hi": "x_hi", "weight": "count"}
    )


def table(kind, h, *args, axis="x", **options):
    """Return the table a chart of the histogram draws."""
    compute = getattr(_chart_numbers, kind)
    defining = {"fan": (), "ridge": ("grid",)}.get(kind, ("edges",))
    options |= dict(zip(defining, args, strict=True)) if args else {}
    statistic, looks = split_options(options, compute)
    return EXPORT[kind](compute(h, axis, **statistic), **looks)


def drawn(chart, d, *args, **options):
    """Return the axes of a chart of a dist-frame fixture."""
    return getattr(charts, f"plot_{chart}")(_hist(d), "x", *args, **options).axes[0]


def _prep_fan(d, **kwargs):
    return table("fan", _hist(d), **kwargs)


def _prep_shares(d, *args, **kwargs):
    return table("shares", _hist(d), *args, group="group", **kwargs)


def _prep_heatmap(d, *args, **kwargs):
    return table("heatmap", _hist(d), *args, **kwargs)


def _prep_ridge(d, *args, **kwargs):
    return table("ridge", _hist(d), *args, group="group", **kwargs)


# the zero bin [-ZERO_TOL, ZERO_TOL) holds the pivot 0: it is the pivot bin
LIKERT = [-np.inf, -0.1, -0.05, -ZERO_TOL, ZERO_TOL, 0.05, 0.1, np.inf]


def is_zero(c):
    return (c["bin_lo"] == -ZERO_TOL) & (c["bin_hi"] == ZERO_TOL)


def one(d):
    return d[d["group"] == "a"]


def test_fan(binned):
    c = _prep_fan(binned, quantiles="quartiles")
    assert set(c["label"]) == {"25-75%", "median"}
    band = c[c["label"] == "25-75%"]
    assert (band["dist"] >= 0).all()


def test_stacked_self_adds_to_one(binned):
    c = _prep_shares(one(binned), LIKERT)
    tops = c.groupby("x")["dist"].sum()
    assert np.allclose(tops, 1.0)


def test_stacked_base_shares(binned):
    c = _prep_shares(one(binned), LIKERT, normalize="base")
    tops = c.groupby("x")["dist"].sum().sort_index()
    # attrition: the stacks reach 1 in January, less after
    assert tops.iloc[0] == pytest.approx(1.0)
    assert (tops.iloc[1:] < 1).all()


def test_areas_and_steps_take_one_group(binned):
    for kind in ("area", "step"):
        with pytest.raises(ValueError, match="one group"):
            drawn("shares", binned, LIKERT, group="group", kind=kind)
    drawn("shares", binned, LIKERT, group="group", kind="bar")


@pytest.mark.parametrize("kind", ["area", "step", "bar"])
def test_every_kind_draws_both_stackings(binned, kind):
    for pivot in (None, 0.0):
        assert drawn("shares", one(binned), LIKERT, pivot=pivot, kind=kind).has_data()


def _spans(ax):
    """Return the lower and upper end of what is drawn per x and colour."""
    spans = {}
    for bar in ax.patches:
        key = (round(bar.get_x(), 6), to_hex(bar.get_facecolor(), keep_alpha=True))
        ends = [bar.get_y(), bar.get_y() + bar.get_height(), *spans.get(key, [])]
        spans[key] = [min(ends), max(ends)]
    return spans


@pytest.mark.parametrize(
    ("pivot", "side"),
    [(None, "positive"), (0.0, "positive"), (0.0, "negative"), (0.0, "center")],
)
def test_the_bars_are_those_of_the_table(binned, pivot, side):
    # plotly_shares and the viewer's files draw from the table, so both must agree
    options = {"pivot": pivot, "pivot_side": side}
    c = _prep_shares(binned, LIKERT, **options)
    spans = _spans(
        drawn("shares", binned, LIKERT, group="group", kind="bar", **options)
    )
    assert len(spans) == len(c)
    for x, color, floor, value in zip(
        date2num(c["x"]), c["color"], c["floor"], c["value"], strict=True
    ):
        ends = spans[round(x, 6), color]
        assert ends == pytest.approx(sorted([floor, value]))


def test_the_cells_are_those_of_the_table(binned):
    edges = [-0.1, -0.05, -ZERO_TOL, ZERO_TOL, 0.05, 0.1]
    c = _prep_heatmap(one(binned), edges)
    (mesh,) = drawn("heatmap", one(binned), edges).collections
    density = np.ma.filled(mesh.get_array(), 0.0).reshape(len(edges) - 1, -1)
    expected = c.pivot_table(index="bin_lo", columns="x", values="z")
    assert np.allclose(density, expected)
    corners = mesh.get_coordinates()
    assert np.allclose(corners[:, 0, 1], edges)
    assert np.allclose(corners[0, :-1, 0], date2num(expected.columns))


def test_a_gap_between_the_cells_stays_empty():
    data = {x: ([(0.0, 1.0), (2.0, 3.0)], [0.4, 0.6]) for x in range(2)}
    (mesh,) = plot_heatmap(data).axes[0].collections
    density = mesh.get_array().reshape(3, -1)
    assert np.ma.getmaskarray(density).all(axis=1).tolist() == [False, True, False]
    data[1] = ([0.0, 1.5, 3.0], [0.4, 0.6])
    with pytest.raises(ValueError, match="must not overlap"):
        plot_heatmap(data)


def test_the_bands_are_those_of_the_table(binned):
    c = _prep_fan(binned, quantiles="deciles")
    ax = drawn("fan", binned, quantiles="deciles")
    for band in ax.collections:
        rows = c[c["label"] == band.get_label()].sort_values("x")
        assert len(rows) > 0
        points = band.get_paths()[0].vertices
        for x, floor, value in zip(
            date2num(rows["x"]), rows["floor"], rows["value"], strict=True
        ):
            heights = points[np.isclose(points[:, 0], x), 1]
            assert (heights.min(), heights.max()) == pytest.approx((floor, value))


@pytest.mark.parametrize("direction", ["up", "down"])
def test_the_curves_are_those_of_the_table(binned, direction):
    grid = np.linspace(-0.1, 0.1, 41)
    options = {"direction": direction, "height": 1.5}
    c = _prep_ridge(binned, grid, **options)
    ax = drawn("ridge", binned, grid, group="group", zeroline=False, **options)
    expected = [one["value"].to_numpy() for _, one in c.groupby(["floor", "sub"])]
    assert len(ax.lines) == len(expected)
    for line, value in zip(ax.lines, expected, strict=True):
        assert line.get_ydata() == pytest.approx(value)


def test_diverging_zero_bin_first_above_axis(binned):
    c = _prep_shares(binned, LIKERT, pivot=0.0)
    zero = c[is_zero(c)]
    assert (zero["floor"] == 0).all() and (zero["dist"] >= 0).all()
    assert (c[c["bin_hi"] <= -ZERO_TOL]["dist"] <= 0).all()
    # nearest the axis first: [-5%, -tol) starts at the axis, the tail furthest out
    near = c[(c["bin_lo"] == -0.05) & (c["bin_hi"] == -ZERO_TOL)]
    assert (near["floor"] == 0).all()
    # each bar adds up to 100% in absolute size
    assert np.allclose(
        c.groupby(["x", "group"])["dist"].apply(lambda v: v.abs().sum()), 1.0
    )


def test_diverging_straddling_bin_is_the_pivot_bin(binned):
    c = _prep_shares(one(binned), [-np.inf, -0.05, 0.05, np.inf], pivot=0.0)
    mid = c[(c["bin_lo"] == -0.05) & (c["bin_hi"] == 0.05)]
    assert (mid["floor"] == 0).all() and (mid["dist"] > 0).all()
    with pytest.raises(ValueError, match="within the edges"):
        _prep_shares(binned, [0.01, 0.05, np.inf], pivot=0.0)


def test_heatmap(binned):
    e = np.round(np.linspace(-0.1, 0.1, 21), 6)
    e = np.sort(np.concatenate([e[e != 0], [-ZERO_TOL, ZERO_TOL]]))
    c = _prep_heatmap(one(binned), e)
    assert np.allclose(
        c["z"] * (c["bin_hi"] - c["bin_lo"]), _prep_shares(one(binned), e)["dist"]
    )


def test_ridge_defaults(binned):
    grid = np.round(np.linspace(-0.1, 0.1, 81), 6)
    c = _prep_ridge(binned, grid, smooth=0.005)
    assert (c["dist"] >= 0).all()
    newest = c["row"].max()
    assert (c.loc[c["row"] == newest, "floor"] == 0).all()


def test_ridge_drop_leaves_bins_out_of_the_curves(binned):
    grid = np.round(np.linspace(-0.1, 0.1, 81), 6)
    zero = (-ZERO_TOL, ZERO_TOL)
    dropped = _prep_ridge(binned, grid, drop=[zero])
    kept = _prep_ridge(binned, grid)
    at0 = kept["x"].abs() < ZERO_TOL
    # the zero bin is out of the curves, so they are lower there
    assert dropped.loc[at0, "dist"].max() < kept.loc[at0, "dist"].max()
    assert "bin_lo" not in dropped.columns


def test_ridge_drop_must_fit_bins(binned):
    grid = np.round(np.linspace(-0.1, 0.1, 81), 6)
    with pytest.raises(ValueError, match="reach across"):
        _prep_ridge(binned, grid, drop=[(-0.001, 0.0005)])


def test_ridge_grid_into_open_tail_raises(binned):
    with pytest.raises(ValueError, match="open tail"):
        _prep_ridge(binned, np.linspace(-0.5, 0.5, 11))


def test_check_coords_rejects_inconsistent(binned):
    c = _prep_fan(binned)
    c.loc[0, "value"] += 1
    with pytest.raises(ValueError, match="floor \\+ dist"):
        check_coords(c)


def test_diverging_pivot_side_negative(binned):
    c = _prep_shares(binned, LIKERT, pivot_side="negative", pivot=0.0)
    zero = c[is_zero(c)]
    assert (zero["floor"] == 0).all() and (zero["dist"] <= 0).all()
    # the next bin down starts where the zero bin ends
    near = c[(c["bin_lo"] == -0.05) & (c["bin_hi"] == -ZERO_TOL)]
    near = near.set_index(["x", "group"])
    assert np.allclose(near["floor"], zero.set_index(["x", "group"])["value"])


def test_diverging_pivot_side_center(binned):
    c = _prep_shares(binned, LIKERT, pivot_side="center", normalize="base", pivot=0.0)
    zero = c[is_zero(c)].set_index(["x", "group"])
    assert np.allclose(zero["floor"], -zero["value"])  # symmetric about the axis
    above = c[(c["bin_lo"] == ZERO_TOL) & (c["bin_hi"] == 0.05)]
    above = above.set_index(["x", "group"])
    below = c[(c["bin_lo"] == -0.05) & (c["bin_hi"] == -ZERO_TOL)]
    below = below.set_index(["x", "group"])
    assert np.allclose(above["floor"], zero["value"])
    assert np.allclose(below["floor"], zero["floor"])


def test_shares_x_is_the_period_start(binned):
    c = _prep_shares(one(binned), LIKERT, pivot=0.0)
    assert set(c["x"]) == set(one(binned)["time"])
    # two groups side by side within the period, the first at its start
    g = _prep_shares(binned, LIKERT, pivot=0.0)
    first, second = g[g["sub"] == 0], g[g["sub"] == 1]
    assert set(first["x"]) == set(binned["time"])
    assert (second["x"].to_numpy() > first["x"].to_numpy()).all()
    assert (second["x"].dt.month.to_numpy() == first["x"].dt.month.to_numpy()).all()


def test_base_is_first_of_year_whatever_the_day(binned):
    shifted = binned.assign(time=binned["time"] + pd.Timedelta(days=14))
    a = _prep_shares(one(binned), LIKERT, normalize="base")["dist"].to_numpy()
    b = _prep_shares(one(shifted), LIKERT, normalize="base")["dist"].to_numpy()
    assert np.allclose(a, b)


def _cbar_axes(fig):
    return fig.axes[1:]


def test_stacked_colorbar_points_to_the_open_ends(binned):
    ax = drawn("shares", one(binned), LIKERT)
    (cax,) = _cbar_axes(ax.figure)
    assert cax._colorbar.extend == "both"
    assert ax.get_legend() is None


def test_stacked_colorbar_auto_closed_for_finite_edges(binned):
    ax = drawn("shares", one(binned), [-0.2, -0.05, 0.05, 0.2])
    (cax,) = _cbar_axes(ax.figure)
    assert cax._colorbar.extend == "neither"
    labels = [t.get_text() for t in cax.get_yticklabels()]
    assert labels == ["-0.2", "-0.05", "0.05", "0.2"]


def test_diverging_colorbar(binned):
    ax = drawn("shares", binned, LIKERT, group="group", pivot=0.0, kind="bar")
    (cax,) = _cbar_axes(ax.figure)
    assert cax._colorbar.extend == "both"
    assert ax.get_legend() is None
    labels = [t.get_text() for t in cax.get_yticklabels()]
    assert labels == ["-0.1", "-0.05", "-0.0001", "0.0001", "0.05", "0.1"]


def test_heatmap_colorbar_open_when_capped(binned):
    edges = [-0.2, -0.1, -ZERO_TOL, ZERO_TOL, 0.1, 0.2]
    highest = _prep_heatmap(one(binned), edges)["z"].max()
    for vmax, extend in ((highest / 2, "max"), (None, "neither")):
        ax = drawn("heatmap", one(binned), edges, vmax=vmax)
        (cax,) = _cbar_axes(ax.figure)
        assert cax._colorbar.extend == extend


@pytest.mark.parametrize(("direction", "front"), [("up", 0), ("down", -1)])
def test_ridge_shade_front_row_darkest(binned, direction, front):
    grid = np.round(np.linspace(-0.1, 0.1, 81), 6)
    ax = drawn("ridge", one(binned), grid, fill="shade", direction=direction)
    # bottom row first
    fills = sorted(ax.collections, key=lambda p: p.get_paths()[0].vertices[:, 1].min())
    grey = [p.get_facecolor()[0][0] for p in fills]  # red channel
    order = [p.get_zorder() for p in fills]
    assert grey[front] == 0.0
    assert grey == sorted(grey, reverse=front == -1)
    assert order == sorted(order, reverse=front == 0)


def test_fan_caps_a_quantile_in_an_open_tail():
    # 30% of the mass beyond the last finite edge: the 90% quantile is in the tail
    d = pd.DataFrame(
        {
            "time": pd.Timestamp("2024-01-01"),
            "group": "all",
            "lo": [-np.inf, -0.1, 0.0, 0.1],
            "hi": [-0.1, 0.0, 0.1, np.inf],
            "weight": [0.0, 35.0, 35.0, 30.0],
        }
    )
    with pytest.warns(UserWarning, match="open tail"):
        c = _prep_fan(d, quantiles="deciles")
    band = c[c["label"].str.startswith("10-90%")]
    assert band["value"].iloc[0] == pytest.approx(0.1)  # the last finite edge
    assert np.isfinite(band["floor"]).all()


def test_fan_leaves_an_empty_period_empty():
    d = pd.DataFrame(
        {
            "time": pd.to_datetime(["2024-01-01", "2024-02-01"]).repeat(2),
            "group": "all",
            "lo": [0.0, 1.0] * 2,
            "hi": [1.0, 2.0] * 2,
            "weight": [1.0, 1.0, 0.0, 0.0],
        }
    )
    c = _prep_fan(d, quantiles="quartiles")
    feb = c[c["x"] == pd.Timestamp("2024-02-01")]
    assert feb["value"].isna().all()


def test_ridge_rejects_bad_direction(binned):
    grid = np.linspace(-0.05, 0.05, 11)
    with pytest.raises(KeyError, match="sideways"):
        _prep_ridge(binned, grid, direction="sideways")


def test_stacked_rejects_colliding_labels_and_short_colours(binned):
    grid = LIKERT
    with pytest.raises(ValueError, match="same label"):
        _prep_shares(one(binned), grid, label_fmt=lambda lo, hi: "x")
    with pytest.raises(ValueError, match="one colour per bin"):
        _prep_shares(one(binned), grid, colors=["red"])


@pytest.fixture
def by_amount():
    """Return a histogram over a amount axis and growth, no time axis."""
    rng = np.random.default_rng(1)
    amount = [-np.inf, 10.0, 20.0, np.inf]
    growth = np.round(np.linspace(-0.1, 0.1, 41), 6)
    rows = [
        {"amount_lo": lo, "amount_hi": hi, "x_lo": a, "x_hi": b, "count": int(c)}
        for lo, hi in itertools.pairwise(amount)
        for a, b, c in zip(
            growth[:-1], growth[1:], rng.integers(1, 50, 40), strict=True
        )
    ]
    return pd.DataFrame(rows)


def test_ridge_over_an_interval_axis(by_amount):
    names = {-np.inf: "low", 10.0: "middle", 20.0: "high"}
    grid = np.round(np.linspace(-0.09, 0.09, 37), 6)
    c = table(
        "ridge", by_amount, grid, x="amount", line_labels=names, order="oldest_first"
    )
    assert c.groupby("label")["floor"].first().to_dict() == {
        "low": 0.0,
        "middle": 1.0,
        "high": 2.0,
    }
    assert set(c["row"]) == set(names)  # the lower edges
    ax = plot_ridge(by_amount, "x", grid, x="amount", line_labels=names).axes[0]
    assert {t.get_text() for t in ax.get_yticklabels()} == {"low", "middle", "high"}


def test_fan_shares_heatmap_over_a_category(binned):
    h = _hist(binned).drop(columns="date")  # rows: the groups
    fan = table("fan", h, quantiles="quartiles", x="group", x_labels={"a": "A"})
    assert sorted(fan["x"].unique()) == [0.0, 1.0]
    assert set(fan["row"]) == {"A", "b"}
    plot_fan(h, "x", quantiles="quartiles", x="group", x_labels={"a": "A"})
    shares = table("shares", h, LIKERT, x="group")
    assert np.allclose(shares.groupby("x")["dist"].sum(), 1.0)
    plot_shares(h, "x", LIKERT, x="group", kind="bar")
    heat = table("heatmap", h, [-0.1, 0.0, 0.1], x="group", interpolate=True)
    assert set(heat["row"]) == {"a", "b"}
    plot_heatmap(h, "x", [-0.1, 0.0, 0.1], x="group", interpolate=True)


KINDS = ["fan", "ridge", "shares", "heatmap"]


#: The export function of each chart.
EXPORT = {
    "fan": charts.fan.fan_table,
    "ridge": charts.ridge.ridge_table,
    "shares": charts.shares.shares_table,
    "heatmap": charts.heatmap.heatmap_table,
}


#: An option per kind that changes the coords.
OPTION = {
    "fan": {"alpha": 0.5},
    "ridge": {"height": 0.5},
    "shares": {"pivot": 0.0},
    "heatmap": {"vmax": 10.0},
}


def _inputs(kind):
    rows = pd.date_range("2024-01-01", periods=3, freq="MS")
    edges = np.array([-0.02, 0.0, 0.02, 0.04])
    points = np.linspace(-0.02, 0.04, 7)
    return {
        "fan": {r: ([0.25, 0.5, 0.75], [-0.01, 0.0, 0.01]) for r in rows},
        "ridge": {r: (points, np.exp(-(points**2) / 1e-4)) for r in rows},
        "shares": {r: (edges, [0.2, 0.5, 0.3]) for r in rows},
        "heatmap": {r: (edges, [0.2, 0.5, 0.3]) for r in rows},
    }[kind]


@pytest.mark.parametrize("kind", KINDS)
def test_a_chart_has_every_option_of_its_statistic_with_the_same_default(kind):
    compute = inspect.signature(getattr(_chart_numbers, kind)).parameters
    plot = inspect.signature(getattr(charts, f"plot_{kind}")).parameters
    for name, parameter in list(compute.items())[2:]:  # without h and axis
        given = parameter.default
        expected = None if given is inspect.Parameter.empty else given
        assert plot[name].default == expected, name


def test_prep_plots_take_any_engine_and_interval_groups():
    pl = pytest.importorskip("polars")
    rng = np.random.default_rng(0)
    panel = pd.DataFrame(
        {
            "date": rng.choice(pd.date_range("2024-01-01", periods=3, freq="MS"), 3000),
            "amount": rng.choice([5, 15, 25], 3000),
            "growth": rng.normal(0.02, 0.02, 3000),
        }
    )
    edges = [-np.inf, *np.round(np.linspace(-0.3, 0.3, 61), 6), np.inf]
    h = binstats.histogram(
        panel, {"date": None, "amount": [-np.inf, 10, 20, np.inf], "growth": edges}
    )
    lazy = pl.from_pandas(h).lazy()
    assert len(table("fan", lazy, axis="growth", quantiles="quartiles")) > 0
    grid = np.round(np.linspace(-0.1, 0.1, 21), 6)
    ridge = table("ridge", h, grid, axis="growth", group="amount")
    assert ridge["group"].nunique() == 3
    with pytest.raises(KeyError, match="no axis"):
        table("fan", h, axis="growth", x="nope")


#: What each chart needs besides the histogram and the axis.
DEFINING = {
    "fan": {},
    "ridge": {"grid": np.linspace(-0.05, 0.05, 11)},
    "shares": {"edges": LIKERT},
    "heatmap": {"edges": [-0.1, -0.05, 0.05, 0.1]},
}


@pytest.mark.parametrize("draw", ["plot", "plotly"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_chart_of_a_histogram_draws_its_numbers(binned, kind, draw):
    if draw == "plotly":
        pytest.importorskip("plotly")
    chart = getattr(charts, f"{draw}_{kind}")
    h = _hist(one(binned))
    numbers = getattr(_chart_numbers, kind)(h, "x", **DEFINING[kind])
    direct = chart(h, "x", **DEFINING[kind], **OPTION[kind])
    from_numbers = chart(numbers, **OPTION[kind])
    if draw == "plotly":
        assert direct == from_numbers
        return
    pixels = []
    for figure in (direct, from_numbers):
        figure.canvas.draw()
        pixels.append(np.asarray(figure.canvas.buffer_rgba()))
    assert np.array_equal(*pixels)


@pytest.mark.parametrize("kind", KINDS)
def test_a_chart_says_what_is_missing_or_unused(binned, kind):
    plot, h = getattr(charts, f"plot_{kind}"), _hist(one(binned))
    with pytest.raises(TypeError, match="give its axis"):
        plot(h)
    with pytest.raises(TypeError, match="give its axis"):
        plot(_inputs(kind), weight="share")
    if DEFINING[kind]:
        with pytest.raises(TypeError, match=f"needs {next(iter(DEFINING[kind]))}"):
            plot(h, "x")


@pytest.mark.parametrize("kind", KINDS)
def test_another_function_draws_the_numbers_of_a_chart(binned, kind):
    def draw(numbers, **looks):
        return numbers, looks

    chart = charts.drawn_with(kind, draw)
    h = _hist(one(binned))
    numbers, looks = chart(h, "x", *DEFINING[kind].values(), freq="Y", title="A title")
    assert looks == {"title": "A title"}
    direct = getattr(_chart_numbers, kind)(h, "x", **DEFINING[kind], freq="Y")
    assert numbers.keys() == direct.keys()
    for key, (at, values) in numbers.items():
        assert np.array_equal(at, direct[key][0])
        assert np.array_equal(values, direct[key][1], equal_nan=True)
    own = _inputs(kind)
    assert chart(own) == (own, {})
    with pytest.raises(TypeError, match="positional"):
        chart(h, "x", *DEFINING[kind].values(), "one too many")


def test_the_colours_of_named_groups_follow_the_names(binned):
    # keyed by the group in the call, by its name in the chart
    figure = plot_ridge(
        _hist(binned),
        "x",
        np.linspace(-0.05, 0.05, 11),
        group="group",
        labels={"b": "Second", "a": "First"},
        colors={"a": "#ff0000", "b": "#00ff00"},
        fill=None,
    )
    colors = {line.get_label(): line.get_color() for line in figure.axes[0].lines}
    assert (colors["First"], colors["Second"]) == ("#ff0000", "#00ff00")
