"""The charts of distributions with plotly, drawn by ``mplchartkit.plotly``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from .. import _chart_numbers
from .._extras import require
from ._common import Curves, as_coords, is_time, numbers_of, span, split_options
from .fan import by_level, fan_table
from .heatmap import heatmap_table, to_cells
from .ridge import ridge_table, to_curves
from .shares import shares_table, to_shares

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    import numpy.typing as npt
    from narwhals.typing import IntoFrame

    require("plotly", "plotly")
    import plotly.graph_objects as go

__all__ = ["plotly_fan", "plotly_heatmap", "plotly_ridge", "plotly_shares"]

#: Colour of the grid lines, and of the lines at zero.
GRID, ZERO = "#e5e5e5", "#888780"


def kit() -> ModuleType:
    """Return ``mplchartkit.plotly``, loaded with the first drawing."""
    require("plotly", "plotly", "mplchartkit")
    import mplchartkit.plotly

    return mplchartkit.plotly


def new_figure(title: str | None) -> go.Figure:
    """Return an empty figure on a white page."""
    require("plotly", "plotly")
    import plotly.graph_objects as go

    figure = go.Figure()
    figure.update_layout(
        title=title,
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin={"t": 60},
        legend_tracegroupgap=0,
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=ZERO)
    return figure


def _format(percent: bool, value_fmt: str | None) -> str | None:
    """Return the number format of the values: ``value_fmt``, else percent or plotly's own."""
    return value_fmt or (".1%" if percent else None)


def _name_categories(figure: go.Figure, coords: pd.DataFrame) -> None:
    """Write the names of the x values that are strings; the mouse shows them too."""
    if "row" in coords.columns:
        rows = coords.groupby("row", sort=False)["x"].mean()
        figure.update_xaxes(tickvals=rows.to_list(), ticktext=rows.index.to_list())


def _table(
    data: Any,
    axis: str | None,
    compute: Callable[..., Curves],
    make: Callable[..., pd.DataFrame],
    options: dict[str, Any],
) -> pd.DataFrame:
    """Return the table a chart is drawn from."""
    statistic, looks = split_options(options, compute)
    return as_coords(numbers_of(data, axis, compute, **statistic), make, **looks)


def plotly_fan(
    data: IntoFrame | Curves,
    axis: str | None = None,
    *,
    title: str | None = None,
    percent: bool = False,
    value_fmt: str | None = None,
    **options: Any,
) -> go.Figure:
    """Plot a fan chart with plotly.

    The interactive counterpart of :func:`plot_fan`.

    Parameters
    ----------
    data : DataFrame or mapping
        Histogram: a pandas, Polars or PySpark frame, with `axis`. Or, without `axis`,
        the numbers to draw, a mapping as for :func:`plot_fan`.
    axis : str, optional
        Axis of the histogram to measure, e.g. ``"delay"``. If None, `data` holds the
        numbers to draw.
    title : str, optional
        Title of the chart.
    percent : bool
        If True, the values are fractions, shown in percent on the y axis.
    value_fmt : str, optional
        Number format of the values in d3's syntax, e.g. ``',.0f'``; it replaces the
        one `percent` gives.
    **options
        What is computed and how it looks: the parameters `quantiles` to `alpha` of
        :func:`plot_fan`.

    Examples
    --------
    >>> fig = charts.plotly_fan(h, "delay", quantiles="deciles")

    From numbers of your own:

    >>> rng = np.random.default_rng(0)
    >>> weeks = pd.date_range("2025-01-06", periods=12, freq="W-MON")
    >>> samples = rng.normal(0.4, 0.1, (12, 1000))  # one row per week
    >>> q = [0.1, 0.25, 0.5, 0.75, 0.9]
    >>> values = np.quantile(samples, q, axis=1).T
    >>> fig = charts.plotly_fan({w: (q, v) for w, v in zip(weeks, values)})
    """
    coords = _table(data, axis, _chart_numbers.fan, fan_table, {**options})
    values = by_level(coords)
    figure = new_figure(title)
    color, fmt = coords["color"].iloc[0], _format(percent, value_fmt)
    if values.shape[1] == 1:  # the median alone, which is no fan
        figure.add_scatter(
            x=values.index.to_numpy(),
            y=values.iloc[:, 0],
            mode="lines",
            line_color=color[:7],
            name="median",
        )
        figure.update_yaxes(tickformat=fmt)
    else:
        kit().fan(
            figure,
            values.index.to_numpy(),
            values.columns.to_numpy(float),
            values.to_numpy(),
            color=color[:7],
            alpha=int(color[7:] or "ff", 16) / 255,
            number_format=fmt,
        )
    # the levels, as in plot_fan, instead of the part between them
    levels = coords.drop_duplicates("label")
    names = {
        f"Middle {100 * (hi - lo):.4g}%": label
        for lo, hi, label in zip(
            levels["q_lo"], levels["q_hi"], levels["label"], strict=True
        )
    }
    figure.for_each_trace(lambda t: t.update(name=names.get(t.name, t.name.lower())))
    _name_categories(figure, coords)
    figure.update_layout(showlegend=True, legend_traceorder="reversed")  # median first
    return figure


def plotly_shares(
    data: IntoFrame | Curves,
    axis: str | None = None,
    edges: npt.ArrayLike | None = None,
    *,
    title: str | None = None,
    percent: bool = False,
    legend: bool = True,
    **options: Any,
) -> go.Figure:
    """Plot stacked or diverging shares with plotly, as bars.

    The interactive counterpart of :func:`plot_shares`.

    Parameters
    ----------
    data : DataFrame or mapping
        Histogram: a pandas, Polars or PySpark frame, with `axis`. Or, without `axis`,
        the numbers to draw, a mapping as for :func:`plot_shares`.
    axis : str, optional
        Axis of the histogram to measure, e.g. ``"delay"``. If None, `data` holds the
        numbers to draw.
    edges : sequence of float, optional
        As for :func:`plot_shares`. Needed with `axis`.
    title : str, optional
        Title of the chart.
    percent : bool
        If True, the values are fractions, shown in percent in the labels of the bins.
        The shares are in percent either way.
    legend : bool
        If True, a legend of the bins.
    **options
        What is computed and how it looks: the parameters `x` to `x_labels` of
        :func:`plot_shares`.

    Examples
    --------
    >>> fig = charts.plotly_shares(h, "delay", [-np.inf, 0, 6, np.inf], pivot=0.0)

    From numbers of your own:

    >>> rng = np.random.default_rng(0)
    >>> weeks = pd.date_range("2025-01-06", periods=12, freq="W-MON")
    >>> edges = np.array([-60, 0, 6, 15, 60])
    >>> counts = [np.histogram(rng.normal(6, 8, 1000), edges)[0] for _ in weeks]
    >>> shares = np.array(counts) / 1000  # one row per week
    >>> data = {w: (edges, s) for w, s in zip(weeks, shares)}
    >>> fig = charts.plotly_shares(data)

    Diverging at zero:

    >>> fig = charts.plotly_shares(data, pivot=0.0)
    """
    looks = {**options, "edges": edges, "percent": percent}
    coords = _table(data, axis, _chart_numbers.shares, shares_table, looks)
    groups = coords["group"].nunique()
    palettes = coords.groupby(["bin_lo", "bin_hi"])["color"].nunique().max() > 1
    sides = {"positive": "high", "negative": "low", "center": "both"}
    figure = new_figure(title)
    for sub, (name, part) in enumerate(coords.groupby("group", sort=False)):
        bins = part.drop_duplicates(["bin_lo", "bin_hi"]).sort_values(
            ["bin_lo", "bin_hi"]
        )
        spots = part.drop_duplicates("x").sort_values("x")
        x, width, place = spots["x"], spots["width"].to_numpy(float), {}
        if groups > 1:
            # bars side by side: x is the period, which the mouse shows, and the
            # offset their place around it
            slot = width / (1 - options.get("gap", 0.15))
            x = x - span(x, sub * slot)
            start = span(x, (sub - groups / 2) * slot)
            if is_time(x):
                x, start = x.dt.round("s"), start / pd.Timedelta(milliseconds=1)
            place = {"offset": start.to_numpy(float)}
        prefix = f"{name}: " if palettes else ""
        kit().shares(
            figure,
            x.to_numpy(),
            bins[["bin_lo", "bin_hi"]].to_numpy(float),
            to_shares(part),
            pivot=options.get("pivot"),
            pivot_side=sides[options.get("pivot_side", "positive")],
            kind="bar",
            width=width,
            colors=bins["color"].tolist(),
            labels=[f"{prefix}{label}" for label in bins["label"]],
            **place,
        )
    _name_categories(figure, coords)
    figure.update_layout(showlegend=legend)
    return figure


def plotly_heatmap(
    data: IntoFrame | Curves,
    axis: str | None = None,
    edges: npt.ArrayLike | None = None,
    *,
    title: str | None = None,
    percent: bool = False,
    value_fmt: str | None = None,
    **options: Any,
) -> go.Figure:
    """Plot a heatmap with plotly.

    The interactive counterpart of :func:`plot_heatmap`: the opacity of a cell follows
    the share per unit of the value.

    Parameters
    ----------
    data : DataFrame or mapping
        Histogram: a pandas, Polars or PySpark frame, with `axis`. Or, without `axis`,
        the numbers to draw, a mapping as for :func:`plot_heatmap`.
    axis : str, optional
        Axis of the histogram to measure, e.g. ``"delay"``. If None, `data` holds the
        numbers to draw.
    edges : sequence of float, optional
        As for :func:`plot_heatmap`. Needed with `axis`.
    title : str, optional
        Title of the chart.
    percent : bool
        If True, the values are fractions, shown in percent in the labels of the bins
        and on the y axis.
    value_fmt : str, optional
        Number format of the values on the y axis in d3's syntax, e.g. ``',.0f'``; it
        replaces the one `percent` gives.
    **options
        What is computed and how it looks: the parameters `x` to `x_labels` of
        :func:`plot_heatmap`.

    Examples
    --------
    >>> fig = charts.plotly_heatmap(h, "delay", np.linspace(-10, 50, 31), levels=5)

    From numbers of your own:

    >>> rng = np.random.default_rng(0)
    >>> weeks = pd.date_range("2025-01-06", periods=12, freq="W-MON")
    >>> edges = np.linspace(0, 0.8, 21)
    >>> counts = [np.histogram(rng.normal(0.4, 0.1, 1000), edges)[0] for _ in weeks]
    >>> shares = np.array(counts) / 1000  # one row per week
    >>> fig = charts.plotly_heatmap({w: (edges, s) for w, s in zip(weeks, shares)})
    """
    looks = {**options, "edges": edges, "percent": percent}
    coords = _table(data, axis, _chart_numbers.heatmap, heatmap_table, looks)
    x, sides, cells = to_cells(coords)
    names = dict(zip(coords["bin_lo"], coords["label"], strict=True))
    figure = new_figure(title)
    kit().heatmap(
        figure,
        x,
        sides,
        cells,
        levels=options.get("levels"),
        color=coords["color"].iloc[0][:7],
        vmax=float(coords["vmax"].iloc[0]),
        labels=[names.get(side, "") for side in sides[:-1]],
        showscale=False,
    )
    _name_categories(figure, coords)
    figure.update_yaxes(tickformat=_format(percent, value_fmt))
    return figure


def plotly_ridge(
    data: IntoFrame | Curves,
    axis: str | None = None,
    grid: npt.ArrayLike | None = None,
    *,
    title: str | None = None,
    percent: bool = False,
    value_fmt: str | None = None,
    **options: Any,
) -> go.Figure:
    """Plot a ridgeline with plotly.

    The interactive counterpart of :func:`plot_ridge`.

    Parameters
    ----------
    data : DataFrame or mapping
        Histogram: a pandas, Polars or PySpark frame, with `axis`. Or, without `axis`,
        the numbers to draw, a mapping as for :func:`plot_ridge`.
    axis : str, optional
        Axis of the histogram to measure, e.g. ``"delay"``. If None, `data` holds the
        numbers to draw.
    grid : array_like, optional
        As for :func:`plot_ridge`. Needed with `axis`.
    title : str, optional
        Title of the chart.
    percent : bool
        If True, the values are fractions, shown in percent on the x axis.
    value_fmt : str, optional
        Number format of the values in d3's syntax, e.g. ``',.0f'``; it replaces the
        one `percent` gives.
    **options
        What is computed and how it looks: the parameters `x` to `colors` of
        :func:`plot_ridge`.

    Examples
    --------
    >>> fig = charts.plotly_ridge(h, "delay", np.linspace(-10, 50, 121), freq="Y")

    From numbers of your own:

    >>> rng = np.random.default_rng(0)
    >>> edges = np.linspace(0, 0.8, 41)
    >>> mids = (edges[:-1] + edges[1:]) / 2
    >>> samples = {str(y): rng.normal(0.4, 0.1, 1000) for y in range(2020, 2026)}
    >>> curves = {
    ...     y: (mids, np.histogram(v, edges, density=True)[0]) for y, v in samples.items()
    ... }
    >>> fig = charts.plotly_ridge(curves)
    """
    coords = _table(
        data, axis, _chart_numbers.ridge, ridge_table, {**options, "grid": grid}
    )
    curves = to_curves(coords)
    groups = coords.drop_duplicates("sub").sort_values("sub")
    rows = coords.drop_duplicates("floor").sort_values("floor")
    sign = -1.0 if options.get("direction") == "down" else 1.0
    several = len(groups) > 1
    figure = new_figure(title)
    kit().ridge(
        figure,
        curves.columns.to_numpy(float),
        sign * curves.to_numpy().reshape(len(rows), len(groups), -1),
        labels=rows["label"].tolist(),
        groups=[str(name) for name in groups["group"]] if several else None,
        y=rows["floor"].to_numpy(),
        height=sign,
        peak=1.0,
        colors=groups["color"].tolist(),
        number_format=_format(percent, value_fmt),
    )
    figure.update_yaxes(showgrid=False)
    figure.update_layout(showlegend=several, height=max(400, 22 * len(rows) + 140))
    return figure
