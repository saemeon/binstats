"""The charts of distributions with plotly: the interactive counterparts of the matplotlib ones."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .. import _chart_numbers
from .._extras import require
from ._common import Curves, as_coords, is_time, numbers_of, row_ticks, split_options
from .fan import fan_table
from .heatmap import heatmap_table
from .ridge import ridge_table
from .shares import shares_table

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt
    import pandas as pd
    from narwhals.typing import IntoFrame

    require("plotly", "plotly")
    import plotly.graph_objects as go

__all__ = ["plotly_fan", "plotly_heatmap", "plotly_ridge", "plotly_shares"]

#: One day in milliseconds, plotly's unit of a bar's width on a time axis.
DAY_MS = 86_400_000
#: Layout of the charts: white, with light grid lines.
WHITE = {
    "plot_bgcolor": "white",
    "xaxis": {"gridcolor": "#e5e5e5"},
    "yaxis": {"gridcolor": "#e5e5e5", "zerolinecolor": "#888780"},
}


def _rgba(colour: str, alpha: float | None = None) -> str:
    """Return ``#rrggbb[aa]`` as ``rgba(...)``; ``alpha`` replaces the colour's own."""
    hex_ = colour.lstrip("#")
    r, g, b = (int(hex_[i : i + 2], 16) for i in (0, 2, 4))
    own = int(hex_[6:8], 16) / 255 if len(hex_) == 8 else 1.0
    return f"rgba({r},{g},{b},{own if alpha is None else alpha:.3f})"


def _format(percent: bool, value_fmt: str | None) -> str | None:
    """Return the number format of the values: ``value_fmt``, else percent or plotly's own."""
    return value_fmt or (".1%" if percent else None)


def _edge(x: pd.Series, y: pd.Series) -> dict[str, Any]:
    """Return an invisible line, the lower edge of the area the next trace fills."""
    return {
        "x": x.to_list(),
        "y": y.to_list(),
        "line": {"width": 0},
        "showlegend": False,
        "hoverinfo": "skip",
    }


def _label_rows(figure: go.Figure, coords: pd.DataFrame) -> None:
    """Name the x ticks after the rows, where the x values are categories."""
    ticks = row_ticks(coords)
    if ticks is not None:
        figure.update_xaxes(tickvals=ticks.to_list(), ticktext=ticks.index.to_list())


def _coords(
    data: Any,
    axis: str | None,
    compute: Callable[..., Curves],
    make: Callable[..., pd.DataFrame],
    options: dict[str, Any],
) -> pd.DataFrame:
    """Return the table to draw: ``options`` of the statistic go to ``compute``, the others to ``make``."""
    statistic, looks = split_options(options, compute)
    return as_coords(
        numbers_of(data, axis, compute, **statistic), make, keep=("percent",), **looks
    )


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
    require("plotly", "plotly")
    import plotly.graph_objects as go

    coords = _coords(data, axis, _chart_numbers.fan, fan_table, {**options})
    figure = go.Figure()
    for label, band in coords.groupby("label", sort=False):
        band = band.sort_values("x")
        x, value, color = band["x"], band["value"].to_list(), band["color"].iloc[0]
        if band["q_lo"].iloc[0] == band["q_hi"].iloc[0]:  # the median
            line = {"color": _rgba(color, 1.0), "width": 2}
            figure.add_trace(go.Scatter(x=x.to_list(), y=value, line=line, name=label))
            continue
        figure.add_trace(go.Scatter(_edge(x, band["floor"])))
        figure.add_trace(
            go.Scatter(
                x=x.to_list(),
                y=value,
                line={"width": 0},
                fill="tonexty",
                fillcolor=_rgba(color),
                name=label,
            )
        )
    figure.update_traces(mode="lines")  # no markers on a short line
    figure.update_yaxes(tickformat=_format(percent, value_fmt))
    figure.update_layout(title=title, margin={"t": 60}, **WHITE)
    _label_rows(figure, coords)
    return figure


def _bars(
    coords: pd.DataFrame, names: pd.Series, title: str | None, fmt: str | None
) -> go.Figure:
    """Return segments from ``floor`` to ``value`` over ``[x, x + width)``, one trace per name."""
    require("plotly", "plotly")
    import plotly.graph_objects as go

    unit = DAY_MS if is_time(coords["x"]) else 1
    y = f"%{{y:{fmt}}}" if fmt else "%{y}"
    figure = go.Figure()
    for name, one in coords.groupby(names, sort=False):
        figure.add_trace(
            go.Bar(
                x=one["x"].to_list(),
                y=one["dist"].to_list(),
                base=one["floor"].to_list(),
                width=(one["width"] * unit).to_list(),
                offset=0,
                marker={
                    "color": [_rgba(c) for c in one["color"]],
                    "line": {"width": 0},
                },
                name=str(name),
                hovertemplate=f"{name}<br>%{{x}}: {y}<extra></extra>",
            )
        )
    figure.update_yaxes(tickformat=fmt)
    figure.update_layout(
        title=title, margin={"t": 60}, barmode="overlay", bargap=0, **WHITE
    )
    _label_rows(figure, coords)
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
        The shares are in percent either way. A table has its labels already.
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
    coords = _coords(
        data,
        axis,
        _chart_numbers.shares,
        shares_table,
        {**options, "edges": edges, "percent": percent},
    )
    names = coords["label"].astype(str)
    if coords.groupby(["bin_lo", "bin_hi"])["color"].nunique().max() > 1:
        # groups with their own colours get legend entries each
        names = coords["group"].astype(str) + ": " + names
    figure = _bars(coords, names, title, ".0%")
    figure.update_traces(showlegend=legend)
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
        and on the y axis. With a table, it must be the one the table was made with.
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
    coords = _coords(
        data,
        axis,
        _chart_numbers.heatmap,
        heatmap_table,
        {**options, "edges": edges, "percent": percent},
    )
    figure = _bars(coords, coords["label"], title, _format(percent, value_fmt))
    figure.update_traces(showlegend=False)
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
    require("plotly", "plotly")
    import plotly.graph_objects as go

    coords = _coords(
        data, axis, _chart_numbers.ridge, ridge_table, {**options, "grid": grid}
    )
    fmt = _format(percent, value_fmt)
    hover_x = f"%{{x:{fmt}}}" if fmt else "%{x}"
    several = coords["group"].drop_duplicates().size > 1
    figure = go.Figure()
    shown = set()
    ticks: dict[float, str] = {}
    # from the top down, so that a lower line's curve covers the one above
    heads = coords.drop_duplicates(["floor", "sub"])
    heads = heads.sort_values(["floor", "sub"], ascending=[False, True])
    curves = dict(list(coords.groupby(["floor", "sub"])))
    for floor, sub in zip(heads["floor"], heads["sub"], strict=True):
        one = curves[floor, sub].sort_values("x")
        label, group = one["label"].iloc[0], one["group"].iloc[0]
        color = one["color"].iloc[0]
        ticks[floor] = str(label)
        figure.add_trace(go.Scatter(_edge(one["x"], one["floor"])))
        figure.add_trace(
            go.Scatter(
                x=one["x"].to_list(),
                y=one["value"].to_list(),
                fill="tonexty",
                fillcolor=_rgba(color, 0.55),
                line={"color": _rgba(color, 1.0), "width": 1},
                name=str(group),
                legendgroup=str(group),
                showlegend=several and group not in shown,
                hovertemplate=f"{label} · {group}<br>{hover_x}<extra></extra>"
                if several
                else f"{label}<br>{hover_x}<extra></extra>",
            )
        )
        shown.add(group)
    figure.update_traces(mode="lines")  # no markers on a short line
    figure.update_xaxes(tickformat=fmt)
    figure.update_yaxes(
        tickvals=list(ticks), ticktext=list(ticks.values()), showgrid=False
    )
    figure.update_layout(
        title=title, margin={"t": 60}, height=max(400, 22 * len(ticks) + 140), **WHITE
    )
    return figure
