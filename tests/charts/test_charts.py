"""Tests for binstats.charts: charts of distributions from numpy inputs or tables."""

import datetime
import inspect
import re
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from binstats import charts
from binstats.charts import (
    plot_fan,
    plot_heatmap,
    plot_ridge,
    plot_shares,
)
from binstats.charts._common import COLORS
from binstats.charts.fan import fan_table
from binstats.charts.heatmap import heatmap_table
from binstats.charts.ridge import ridge_table
from binstats.charts.shares import shares_table


def test_fan_rejects_several_groups():
    pair = ([0.25, 0.5, 0.75], [-0.01, 0.0, 0.01])
    with pytest.raises(ValueError, match="one group"):
        fan_table({(0, "a"): pair, (0, "b"): pair})


def _cbar_axes(fig):
    return fig.axes[1:]


@pytest.mark.parametrize(
    "bins",
    [
        [(-np.inf, 0.0), (0.0, 0.0), (0.0, np.inf)],  # a bin of zero width
        [(-np.inf, 0.0), (0.0, np.inf)],  # one finite edge
        [(0.0, 1.0), (2.0, 3.0)],  # a gap
    ],
)
def test_bins_without_a_colorbar_get_a_legend(bins):
    share = [1 / len(bins)] * len(bins)
    fig = plot_shares(dict.fromkeys(range(3), (bins, share)))
    assert not _cbar_axes(fig)
    assert len(fig.axes[0].get_legend().get_texts()) == len(bins)
    plt.close(fig)


def test_shares_colorbar_labels_the_edges_in_percent():
    bins = [-np.inf, -0.05, 0.0, np.inf]
    fig = plot_shares({x: (bins, [0.2, 0.5, 0.3]) for x in range(3)}, percent=True)
    (cbar,) = _cbar_axes(fig)
    assert [t.get_text() for t in cbar.get_yticklabels()] == ["-5%", "0%"]
    plt.close(fig)


def test_layout_fan_from_samples():
    """The fan layout needs no histogram: quantiles of samples per row."""
    rng = np.random.default_rng(1)
    levels = [0.1, 0.25, 0.75, 0.9, 0.5]
    rows = pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"])
    quantiles = {
        r: (levels, np.quantile(rng.normal(0.02, 0.01, 500), levels)) for r in rows
    }
    c = fan_table(quantiles)
    assert set(c["label"]) == {"10-90%", "25-75%", "median"}
    assert set(c["group"]) == {"all"}
    med = c[c["label"] == "median"].sort_values("x")
    assert med["value"].tolist() == pytest.approx([quantiles[r][1][4] for r in rows])
    band = c[c["label"] == "10-90%"].sort_values("x")
    assert (band["floor"] + band["dist"]).tolist() == pytest.approx(
        band["value"].tolist()
    )


def test_layout_fan_rejects_unpaired_levels_and_missing_median():
    with pytest.raises(ValueError, match="pair up"):
        fan_table({0: ([0.1, 0.5], [0.0, 0.1])})
    with pytest.raises(ValueError, match=r"0.5"):
        fan_table({0: ([0.1, 0.9], [0.0, 0.1])})
    with pytest.raises(ValueError, match="same quantile levels"):
        fan_table({0: ([0.1, 0.5, 0.9], [0, 1, 2]), 1: ([0.2, 0.5, 0.8], [0, 1, 2])})


def test_layout_ridge_from_samples():
    """The ridge layout needs no histogram: densities of samples per row."""
    rng = np.random.default_rng(2)
    edges = np.linspace(-0.05, 0.1, 31)
    mids = (edges[:-1] + edges[1:]) / 2
    rows = ["2023", "2024", "2025"]
    densities = {
        r: (
            mids,
            np.histogram(rng.normal(0.02, 0.01 * (i + 1), 2000), edges, density=True)[
                0
            ],
        )
        for i, r in enumerate(rows)
    }
    c = ridge_table(densities, height=1.0)
    assert set(c["group"]) == {"all"} and len(c) == 3 * len(mids)
    # newest first: the last row at baseline 0, the first two rows above
    assert c.groupby("row")["floor"].first().to_dict() == {
        "2025": 0.0,
        "2024": 1.0,
        "2023": 2.0,
    }
    peak = ridge_table(densities, scale="peak")
    assert peak.groupby("row")["dist"].max().to_numpy() == pytest.approx([0.9] * 3)


def test_layout_shares_and_heatmap_from_samples():
    """Stacked shares and the heatmap from np.histogram, no histogram object."""
    rng = np.random.default_rng(3)
    edges = np.array([-0.1, -0.02, 0.0, 0.02, 0.05, 0.1])
    rows = pd.to_datetime(["2024-01-01", "2024-02-01"])
    shares = {}
    for r in rows:
        counts, _ = np.histogram(rng.normal(0.01, 0.02, 1000), edges)
        shares[r] = (edges, counts / counts.sum())  # n + 1 edges, as np.histogram
    c = shares_table(shares)
    top = c.groupby("x")["value"].max()
    assert top.to_numpy() == pytest.approx([1.0, 1.0])  # each stack sums to one
    d = shares_table(shares, pivot=0.0)
    assert (d.loc[d["bin_hi"] <= 0.0, "value"] <= 0).all()  # below the pivot: downward
    h = heatmap_table(shares)
    z = h["z"].to_numpy()
    width = (h["bin_hi"] - h["bin_lo"]).to_numpy()
    assert (z * width).reshape(2, -1).sum(axis=1) == pytest.approx([1.0, 1.0])


def test_colorbar_properties_override_the_defaults():
    edges = np.array([-0.02, 0.0, 0.02, 0.04])
    shares = {
        r: (edges, [0.2, 0.5, 0.3])
        for r in pd.date_range("2024-01-01", periods=3, freq="MS")
    }
    fig = plot_heatmap(
        shares,
        colorbar_properties={"label": "density"},
    )
    assert fig.axes[1].get_ylabel() == "density"
    fig = plot_shares(
        shares,
        colorbar_properties={"label": "band"},
    )
    assert fig.axes[1].get_ylabel() == "band"


KINDS = ["fan", "ridge", "shares", "heatmap"]


#: The export function of each chart.
EXPORT = {
    "fan": fan_table,
    "ridge": ridge_table,
    "shares": shares_table,
    "heatmap": heatmap_table,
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
def test_plot_takes_a_mapping_or_a_histogram(kind):
    plot = getattr(charts, f"plot_{kind}")
    plot(_inputs(kind), **OPTION[kind])
    for other in ([1, 2, 3], EXPORT[kind](_inputs(kind))):
        with pytest.raises(TypeError, match="expected a mapping"):
            plot(other)


@pytest.mark.parametrize("kind", KINDS)
def test_plot_takes_every_coords_option_with_its_default(kind):
    make, plot = (
        EXPORT[kind],
        getattr(charts, f"plot_{kind}"),
    )
    plot_params = inspect.signature(plot).parameters
    for name, p in list(inspect.signature(make).parameters.items())[1:]:
        assert name in plot_params, name
        assert plot_params[name].default == p.default, name


def _band_alpha(c):
    band = c[c["label"] != "median"]
    return {int(color[-2:], 16) / 255 for color in band["color"]}


@pytest.mark.parametrize("n_bands", [6, 5, 1])
def test_fan_alpha_keeps_the_darkest_spot(n_bands):
    lower = np.linspace(0.05, 0.45, n_bands)
    q = [*lower, 0.5, *(1 - lower[::-1])]
    quantiles = {0: (q, np.arange(len(q), dtype=float))}
    (alpha,) = _band_alpha(fan_table(quantiles))
    darkest = 1 - (1 - alpha) ** n_bands
    assert darkest == pytest.approx(1 - 0.78**6, abs=0.01)  # 8-bit alpha
    if n_bands == 6:
        assert alpha == pytest.approx(0.22, abs=0.5 / 255)
    assert _band_alpha(fan_table(quantiles, alpha=0.5)) == {128 / 255}


def test_fan_median_properties_override_the_defaults():
    quantiles = {r: ([0.25, 0.5, 0.75], [-0.01, 0.0, 0.01]) for r in range(3)}
    fig = plot_fan(quantiles, median_properties={"ls": "--", "lw": 2.0})
    (line,) = [ln for ln in fig.axes[0].get_lines() if ln.get_label() == "median"]
    assert (line.get_linestyle(), line.get_linewidth()) == ("--", 2.0)
    plt.close(fig)


def test_properties_reach_their_artists():
    quantiles = {r: ([0.25, 0.5, 0.75], [-0.01, 0.0, 0.01]) for r in range(3)}
    fig = plot_fan(quantiles, band_properties={"hatch": "//"})
    assert fig.axes[0].collections[0].get_hatch() == "//"
    plt.close(fig)

    shares = _inputs("shares")
    fig = plot_shares(shares, band_properties={"alpha": 0.5}, legend=True)
    assert fig.axes[0].collections[0].get_alpha() == 0.5
    plt.close(fig)
    fig = plot_heatmap(shares, cell_properties={"edgecolor": "red"})
    assert fig.axes[0].collections[0].get_edgecolor()[0].tolist() == [1, 0, 0, 1]
    plt.close(fig)

    densities = {
        (r, g): (np.linspace(-1, 1, 5), [0, 1, 2, 1, 0]) for r in range(2) for g in "ab"
    }
    fig = plot_ridge(densities, fill="auto", fill_properties={"hatch": "x"})
    assert fig.axes[0].collections[0].get_hatch() == "x"
    plt.close(fig)


def test_ridge_legend_one_entry_per_group_in_order():
    densities = {
        (r, g): (np.linspace(-1, 1, 5), [0, 1, 2, 1, 0]) for r in range(3) for g in "ba"
    }
    fig = plot_ridge(densities)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert labels == ["b", "a"]
    plt.close(fig)


@pytest.mark.parametrize("n_groups", [2, 3])
def test_ridge_auto_fill_keeps_the_overlap_of_all_groups(n_groups):
    densities = {
        (0, f"g{g}"): (np.linspace(-1, 1, 5), [0, 1, 2, 1, 0]) for g in range(n_groups)
    }
    fig = plot_ridge(densities, fill="auto")
    (alpha,) = {round(c.get_facecolor()[0][3], 3) for c in fig.axes[0].collections}
    assert 1 - (1 - alpha) ** n_groups == pytest.approx(1 - 0.82**2, abs=0.01)
    plt.close(fig)


def test_fan_colorbar_of_the_quantile_levels():
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    quantiles = {r: (q, [-0.02, -0.01, 0.0, 0.01, 0.02]) for r in range(3)}
    c = fan_table(quantiles)
    assert set(zip(c["q_lo"], c["q_hi"], strict=True)) == {
        (0.1, 0.9),
        (0.25, 0.75),
        (0.5, 0.5),
    }
    fig = plot_fan(quantiles)
    (cbar,) = _cbar_axes(fig)
    ticks = [t.get_text() for t in cbar.get_yticklabels()]
    assert ticks == ["10%", "25%", "50%", "75%", "90%"]
    (median,) = cbar.get_lines()
    assert list(median.get_ydata()) == [0.5, 0.5]
    assert fig.axes[0].get_legend() is None
    plt.close(fig)
    fig = plot_fan(quantiles, median=False)
    (cbar,) = _cbar_axes(fig)
    assert not cbar.get_lines()
    plt.close(fig)


def test_shares_palette_per_group():
    edges = np.array([-np.inf, 0.0, 0.02, np.inf])
    shares = {(r, g): (edges, [0.2, 0.5, 0.3]) for r in range(3) for g in "ab"}
    c = shares_table(shares, colors={"a": "Blues"})
    first = c.drop_duplicates(["group", "bin_lo"]).set_index(["group", "bin_lo"])
    assert first.loc[("a", 0.0), "color"] != first.loc[("b", 0.0), "color"]
    fig = plot_shares(shares, kind="bar", colors={"a": "Blues"})
    titles = [cax.get_title() for cax in _cbar_axes(fig)]
    assert titles == ["a", "b"]
    plt.close(fig)
    fig = plot_shares(shares, kind="bar", colors={"a": "Blues"}, legend=True)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert labels[0].startswith("a: ") and labels[-1].startswith("b: ")
    plt.close(fig)


def test_numbers_are_positions_strings_are_categories():
    pair = ([0.1, 0.5, 0.9], [-0.01, 0.0, 0.01])
    assert sorted(fan_table({1: pair, 10: pair, 4: pair})["x"].unique()) == [1, 4, 10]
    assert sorted(fan_table({"1": pair, "10": pair})["x"].unique()) == [0, 1]
    edges = np.array([-1.0, 0.0, 1.0])
    c = shares_table({0.0: (edges, [0.4, 0.6]), 2.0: (edges, [0.5, 0.5])}, dodge=1.0)
    assert set(c["x"]) == {0.0, 2.0}
    assert set(c["width"]) == {2.0}  # the gap between the numbers
    with pytest.raises(ValueError, match="finite"):
        fan_table({-np.inf: pair, 0.0: pair})


def test_percent_false_draws_plain_values():
    pair = ([0.1, 0.5, 0.9], [-0.01, 0.0, 0.01])
    fig = plot_fan({0: pair, 1: pair}, percent=False)
    assert fig.axes[0].get_ylabel() == ""
    plt.close(fig)
    edges = np.array([-np.inf, 0.0, 2.0, np.inf])
    c = shares_table({0: (edges, [0.2, 0.5, 0.3])}, percent=False)
    assert list(c["label"]) == ["< 0", "0 to 2", "≥ 2"]
    fig = plot_shares({0: (edges, [0.2, 0.5, 0.3])}, kind="bar", percent=False)
    assert fig.axes[0].get_ylabel() == "%"  # the shares stay in percent
    plt.close(fig)


def _param_docs(func):
    """Return each parameter's docstring entry, by name."""
    doc = inspect.getdoc(func).split("Parameters\n----------\n")[1]
    for section in ("Returns", "Notes", "Examples"):
        doc = doc.split(f"\n\n{section}\n")[0]
    return dict(re.findall(r"^(\w+) : (.*?)(?=^\w+ : |\Z)", doc, re.M | re.S))


@pytest.mark.parametrize("kind", KINDS)
def test_export_documents_its_options_as_the_plot(kind):
    export = EXPORT[kind]
    plot = getattr(charts, f"plot_{kind}")
    export_docs, plot_docs = _param_docs(export), _param_docs(plot)
    first, *options = inspect.signature(export).parameters
    assert first in export_docs
    for name in options:
        assert export_docs[name].strip() == plot_docs[name].strip(), name


def test_fan_median_stays_a_line_with_a_missing_period():
    q = [0.1, 0.5, 0.9]
    fan = {x: (q, [-0.01, 0.0, 0.01]) for x in range(4)}
    fan[2] = (q, [np.nan] * 3)
    fig = plot_fan(fan, legend=False)
    assert [ln.get_label() for ln in fig.axes[0].get_lines()].count("median") == 1
    plt.close(fig)


def test_fan_median_only_draws_without_a_colorbar():
    fig = plot_fan({x: ([0.5], [0.0]) for x in range(3)})
    assert not _cbar_axes(fig)
    plt.close(fig)


def test_fan_rejects_duplicate_levels_and_empty_input():
    with pytest.raises(ValueError, match="distinct"):
        EXPORT["fan"]({0: ([0.1, 0.1, 0.5, 0.9, 0.9], [0, 0, 1, 2, 2])})
    for kind in KINDS:
        with pytest.raises(ValueError, match="empty"):
            EXPORT[kind]({})


def test_ridge_shade_keeps_the_group_colours():
    grid = np.linspace(-1, 1, 5)
    data = {(r, g): (grid, [0, 1, 2, 1, 0]) for r in "ab" for g in ("x", "z")}
    fig = plot_ridge(data, colors={"x": "#e84133", "z": "#3e5570"})
    legend = fig.axes[0].get_legend()
    assert {h.get_color() for h in legend.legend_handles} == {"#e84133", "#3e5570"}
    plt.close(fig)


def test_ridge_curves_need_the_same_x_values():
    data = {"a": ([0.0, 1.0, 2.0], [0, 1, 0]), "b": ([0.0, 1.5, 2.0], [0, 1, 0])}
    with pytest.raises(ValueError, match="same x values"):
        plot_ridge(data)


def test_ridge_leaves_a_missing_group_out():
    curve = ([0.0, 1.0, 2.0], [0.0, 1.0, 0.0])
    data = {("a", "x"): curve, ("a", "y"): curve, ("b", "x"): curve}
    fig = plot_ridge(data, zeroline=False)
    drawn = [line for line in fig.axes[0].lines if len(line.get_xdata())]
    assert len(drawn) == 3
    plt.close(fig)


def test_ridge_nan_stays_in_its_curve():
    grid = np.linspace(-1, 1, 5)
    c = EXPORT["ridge"](
        {"a": (grid, [0, 1, np.nan, 1, 0]), "b": (grid, [0, 1, 2, 1, 0])}
    )
    assert c["dist"].isna().sum() == 1


def test_ridge_time_labels_are_unique_by_default():
    grid = np.linspace(-1, 1, 5)
    weeks = pd.date_range("2025-01-06", periods=3, freq="W-MON")
    c = EXPORT["ridge"]({w: (grid, [0, 1, 2, 1, 0]) for w in weeks})
    assert c["label"].nunique() == 3


def test_numeric_x_gets_matplotlib_ticks():
    q = [0.1, 0.5, 0.9]
    data = {float(i): (q, [-0.01, 0.0, 0.01]) for i in range(40)}
    assert "row" not in EXPORT["fan"](data).columns
    fig = plot_fan(data, legend=False)
    assert len(fig.axes[0].get_xticks()) < 40
    plt.close(fig)


def test_step_holds_the_last_value_for_one_spacing():
    edges = np.array([-1.0, 0.0, 1.0])
    data = {x: (edges, [0.5, 0.5]) for x in (0.0, 2.0, 4.0)}
    fig = plot_shares(data, kind="step", legend=False)
    path = fig.axes[0].collections[0].get_paths()[0]
    assert path.vertices[:, 0].max() == pytest.approx(6.0)
    plt.close(fig)


def test_sub_day_times_get_a_width():
    edges = np.array([-1.0, 0.0, 1.0])
    hours = pd.date_range("2025-01-06", periods=4, freq="h")
    c = EXPORT["shares"]({h: (edges, [0.5, 0.5]) for h in hours})
    assert c["width"].iloc[0] == pytest.approx(0.8 / 24)


def test_dates_and_periods_are_times_and_mixed_keys_raise():
    q = [0.1, 0.5, 0.9]
    days = [datetime.date(2025, 1, 6), datetime.date(2025, 1, 13)]
    c = EXPORT["fan"]({d: (q, [0, 1, 2]) for d in days})
    assert pd.api.types.is_datetime64_any_dtype(c["x"])
    c = EXPORT["fan"]({pd.Period("2025-01"): (q, [0, 1, 2])})
    assert pd.api.types.is_datetime64_any_dtype(c["x"])
    with pytest.raises(ValueError, match="mix strings"):
        EXPORT["fan"]({1: (q, [0, 1, 2]), "a": (q, [0, 1, 2])})


def test_bars_and_cells_start_at_x_ticks_in_the_middle():
    edges = np.array([-1.0, 0.0, 1.0])
    data = {"a": (edges, [0.5, 0.5]), "b": (edges, [0.5, 0.5])}
    ax = plot_shares(data, kind="bar").axes[0]
    assert ax.patches[0].get_x() == 0.0
    assert ax.get_xticks()[0] == pytest.approx(ax.patches[0].get_width() / 2)
    ax = plot_heatmap(data).axes[0]
    assert ax.collections[0].get_coordinates()[0, :, 0].tolist() == [0.0, 1.0, 2.0]
    assert ax.get_xticks().tolist() == [0.5, 1.5]
    plt.close("all")


def test_heatmap_colorbar_ends_at_vmax():
    edges = np.array([-0.04, 0.0, 0.04])
    data = {x: (edges, [0.4, 0.6]) for x in range(3)}
    fig = plot_heatmap(data, vmax=2.0, color="#94282f")
    (cax,) = _cbar_axes(fig)
    assert cax._colorbar.norm.vmax == 2.0
    plt.close(fig)


def test_heatmap_colorbar_names_the_edges_of_the_classes():
    data = {x: ([0.0, 1.0, 2.0], [0.2, 0.8]) for x in range(3)}
    (cax,) = _cbar_axes(plot_heatmap(data, levels=4))
    labels = [t.get_text() for t in cax.get_yticklabels()]
    assert labels == ["0", "0.2", "0.4", "0.6", "0.8"]
    plt.close("all")


def test_heatmap_levels_give_classes_and_a_legend():
    edges = np.array([-0.04, 0.0, 0.04])
    data = {x: (edges, [0.2 + 0.1 * x, 0.8 - 0.1 * x]) for x in range(4)}
    table = EXPORT["heatmap"](data, levels=4)
    assert table["level"].nunique() <= 4
    assert set(np.round(table["color"].map(lambda c: int(c[-2:], 16) / 255), 2)) <= {
        0.25,
        0.5,
        0.75,
        1.0,
    }
    fig = plot_heatmap(data, levels=4, legend=True)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert labels[0].startswith("≥")  # densest class first
    plt.close(fig)
    with pytest.raises(ValueError, match="needs levels"):
        plot_heatmap(data, legend=True)


def test_heatmap_legend_lists_every_class():
    heat = {x: (np.array([0.0, 1.0, 2.0]), [0.05, 0.95]) for x in range(3)}
    fig = plot_heatmap(heat, levels=5, legend=True)
    assert len(fig.axes[0].get_legend().get_texts()) == 5
    plt.close(fig)


def test_bars_and_cells_reach_the_next_x():
    edges = np.array([0.0, 1.0, 2.0])
    c = EXPORT["heatmap"]({x: (edges, [0.4, 0.6]) for x in (0.0, 1.0, 5.0)})
    assert c.drop_duplicates("x")["width"].tolist() == [1.0, 4.0, 2.5]
    months = pd.date_range("2025-01-01", periods=3, freq="MS")
    s = EXPORT["shares"]({m: (edges, [0.5, 0.5]) for m in months}, dodge=1.0)
    assert s.drop_duplicates("x")["width"].tolist() == [31.0, 28.0, 29.5]


def test_fan_median_only_has_no_legend():
    fig = plot_fan({x: ([0.5], [0.0]) for x in range(3)})
    assert fig.axes[0].get_legend() is None
    plt.close(fig)


def test_ridge_color_sets_a_single_group():
    grid = np.linspace(-1, 1, 5)
    data = {r: (grid, [0, 1, 2, 1, 0]) for r in "ab"}
    assert set(ridge_table(data)["color"]) == {COLORS["dark_gray"]}
    assert set(ridge_table(data, color="#e84133")["color"]) == {"#e84133"}


def test_default_colours_are_the_palette():
    edges = np.array([-np.inf, -0.02, -0.0025, 0.0025, 0.02, np.inf])
    c = shares_table({0: (edges, [0.1, 0.2, 0.4, 0.2, 0.1])}, alpha=1.0)
    by_bin = c.drop_duplicates("bin_lo").set_index("bin_lo")["color"]
    assert by_bin[-np.inf][:7] == COLORS["dark_red"]
    assert by_bin[0.02][:7] == COLORS["dark_blue"]
    fan = fan_table({0: ([0.25, 0.5, 0.75], [-1.0, 0.0, 1.0])})
    assert (
        fan.loc[fan["label"].eq(fan["label"].iloc[0]), "color"]
        .str[:7]
        .eq(COLORS["dark_gray"])
        .all()
    )
    heat = heatmap_table({0: ([-1.0, 0.0, 1.0], [0.4, 0.6])})
    assert heat["color"].str[:7].eq(COLORS["dark_blue"]).all()


def test_a_house_style_runs_without_the_kit():
    # drawn_with computes the numbers for another library, so it needs no mplchartkit
    code = (
        "import sys; sys.modules['mplchartkit'] = None\n"
        f"from {charts.__name__} import drawn_with\n"
        "assert drawn_with('fan', len)({0: ([0.5], [1])}) == 1"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_charts_import_without_pyplot():
    # a fresh interpreter: importing the charts draws nothing and loads no pyplot
    # by the package's own name, so the test also runs where it is installed under another
    code = (
        f"import sys, {charts.__name__}; assert 'matplotlib.pyplot' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
