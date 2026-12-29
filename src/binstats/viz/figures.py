"""Plotly figures from a page's tables (``compute``), one line or bar colour per ``series``.

Every figure takes a table and returns a ``go.Figure``; an empty table gives a note
(``message``) instead. ``fmt`` is a number format (d3, as Plotly takes it), e.g.
``".1%"`` for fractions shown as percent, ``",.0f"`` for counts.
"""

import re
from collections.abc import Mapping, Sequence

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

from .spec import Geography

#: The colour of a reference series (``compute.with_reference``).
REFERENCE = "#888780"
#: Panels per row in a chart per group.
PANELS_PER_ROW = 3
#: The note for an empty selection.
EMPTY = "Nothing to show for this selection."


def _order(table: pl.DataFrame) -> dict:
    """Return the series (and panels) in the table's order (plotly would sort them by label)."""
    order = {"series": table["series"].unique(maintain_order=True).to_list()}
    if "panel" in table.columns:
        order["panel"] = table["panel"].unique(maintain_order=True).to_list()
    return order


def _panelled(figure: go.Figure) -> go.Figure:
    """Shorten the panel titles (plotly writes ``panel=…``) and let each panel keep its own x labels."""
    figure.for_each_annotation(lambda a: a.update(text=a.text.split("=", 1)[-1]))
    figure.update_xaxes(showticklabels=True)
    return figure


def lines(
    table: pl.DataFrame,
    x: str,
    y: str,
    title: str,
    *,
    step: bool = False,
    x_label: str = "",
    reference: str | None = None,
) -> go.Figure:
    """Return a line chart of ``y`` against ``x``, one line per ``series``; one panel per ``panel`` if the table has it.

    ``reference``: the label of a series drawn in grey (and those starting with it).
    """
    if table.is_empty():
        return message(EMPTY)
    panelled = "panel" in table.columns
    names = table["series"].unique(maintain_order=True).to_list()
    grey = {n: REFERENCE for n in names if reference and n.startswith(reference)}
    figure = px.line(
        table.to_pandas(),
        x=x,
        y=y,
        color="series",
        color_discrete_map=grey,
        category_orders=_order(table),
        line_shape="hvh" if step else "linear",
        title=title,
        labels={x: x_label, y: ""},
        facet_col="panel" if panelled else None,
        facet_col_wrap=PANELS_PER_ROW if panelled else None,
    )
    figure.update_layout(legend_title_text="", margin={"t": 60})
    return _panelled(figure) if panelled else figure


def time_series(
    table: pl.DataFrame,
    title: str,
    *,
    time: str = "date",
    reference: str | None = None,
    fmt: str = ".1%",
) -> go.Figure:
    """Return the statistics over time (``compute.series``; with ``panel``, one chart per group).

    With a column ``fmt`` of several formats (statistics in different units, one chart
    each), each chart has its own scale and format.
    """
    figure = lines(table, time, "value", title, reference=reference)
    figure.update_yaxes(tickformat=fmt)
    formats = (
        dict(table.select("series", "fmt").unique().iter_rows())
        if "fmt" in table.columns and not table.is_empty()
        else {}
    )
    if len(set(formats.values())) > 1:
        figure.update_yaxes(matches=None)
        for trace in figure.data:
            if trace.name in formats:
                figure.layout[f"yaxis{trace.yaxis[1:]}"].tickformat = formats[
                    trace.name
                ]
    return figure


def distribution(
    table: pl.DataFrame, title: str, axis_label: str, *, fmt: str = ".1%"
) -> go.Figure:
    """Return the distribution in a month (``compute.distribution``) as steps; ``fmt``: the axis's format."""
    figure = lines(table, "x", "share", title, step=True, x_label=axis_label)
    figure.update_xaxes(tickformat=fmt)
    figure.update_yaxes(tickformat=".1%")
    return figure


#: The colours of the statistics marked on a distribution.
MARKS = (
    "#d6542a",
    "#2a78d6",
    "#3a9a5b",
    "#8a4fbf",
    "#c99a1a",
    "#1a9ab0",
    "#b0426f",
    "#5c6b73",
)


def mark_statistics(
    figure: go.Figure, marks: pl.DataFrame, x_range: tuple[float, float]
) -> go.Figure:
    """Mark statistics on a distribution (``compute.marks``): a dashed line at each value on the axis, its region shaded and a bar along the top, a label each in a list at the top left.

    Only what lies within ``x_range`` is drawn (one far out would stretch the axis);
    a region is cut to it.
    """
    lower, upper = x_range
    rows = marks.select(
        "statistic", "value", "lower", "upper", "fmt", "location"
    ).iter_rows()
    for i, (name, value, low, high, fmt, location) in enumerate(rows):
        colour = MARKS[i % len(MARKS)]
        text = f"{name}: {format(value, fmt)}" if value is not None else name
        if low is not None and high is not None and high > lower and low < upper:
            left, right = max(low, lower), min(high, upper)
            top = 1.0 - 0.025 * i
            figure.add_vrect(
                x0=left,
                x1=right,
                fillcolor=colour,
                opacity=0.06,
                line_width=0,
                layer="below",
            )
            figure.add_shape(
                type="line",
                x0=left,
                x1=right,
                y0=top,
                y1=top,
                yref="paper",
                line={"color": colour, "width": 3},
            )
            text += f" — range [{format(low, fmt)}, {format(high, fmt)})"
        if location and value is not None and lower <= value <= upper:
            figure.add_shape(
                type="line",
                x0=value,
                x1=value,
                y0=0,
                y1=1,
                yref="paper",
                line={"color": colour, "dash": "dash", "width": 1.5},
            )
        figure.add_annotation(
            x=0.01, y=0.93 - 0.065 * i, xref="paper", yref="paper", text=text, showarrow=False, xanchor="left",
            font={"color": colour, "size": 11}, bgcolor="rgba(255,255,255,0.8)",
        )  # fmt: skip
    return figure


def contributions(
    table: pl.DataFrame, title: str, *, time: str = "date", fmt: str = ".1%"
) -> go.Figure:
    """Return the parts stacked per month (``compute.contributions``) and their total as a line.

    With ``panel`` (``compute.contributions_within``), one chart per group, without totals.
    """
    if table.is_empty():
        return message(EMPTY)
    panelled = "panel" in table.columns
    figure = px.bar(
        table.to_pandas(),
        x=time,
        y="contribution",
        color="series",
        category_orders=_order(table),
        title=title,
        labels={"contribution": "", time: ""},
        facet_col="panel" if panelled else None,
        facet_col_wrap=PANELS_PER_ROW if panelled else None,
    )
    if panelled:
        _panelled(figure)
    else:
        total = table.group_by(time).agg(pl.col("contribution").sum()).sort(time)
        figure.add_trace(
            go.Scatter(
                x=total[time].to_list(),
                y=total["contribution"].to_list(),
                name="Total",
                mode="lines",
                line={"color": "black", "width": 2},
            )
        )
    figure.update_layout(barmode="relative", legend_title_text="", margin={"t": 60})
    figure.update_yaxes(tickformat=fmt)
    return figure


def message(text: str) -> go.Figure:
    """Return an empty chart that says what to choose."""
    figure = go.Figure()
    figure.add_annotation(
        text=text,
        showarrow=False,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        font={"size": 14},
    )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return figure


def counts(table: pl.DataFrame, unit: str, *, time: str = "date") -> go.Figure:
    """Return the weight per period and group (``compute.counts``), without a legend."""
    figure = lines(table, time, "count", f"{unit.capitalize()} per point")
    figure.update_layout(showlegend=False)
    return figure


def finer(fmt: str) -> str:
    """Return a number format with one more decimal (``".1%"`` -> ``".2%"``), for changes, which are small; a format without a precision is kept."""
    match = re.search(r"\.(\d+)", fmt)
    if match is None:
        return fmt
    return f"{fmt[: match.start()]}.{int(match.group(1)) + 1}{fmt[match.end() :]}"


def adjusted_title(title: str, sa: bool, raw: int) -> str:
    """Return a title that says whether the series are seasonally adjusted (``sa``) and how many are left raw."""
    note = f" ({raw} series too short or with gaps: not adjusted)" if raw else ""
    return f"{title}, seasonally adjusted{note}" if sa else f"{title}{note}"


def thousands(n: int, separator: str = ",") -> str:
    """Return ``n`` with thousands separators."""
    return f"{n:,}".replace(",", separator)


# ---------------------------------------------------------------------------
# Maps: one function per version (``views.MAPS`` registers them), on a ``spec.Geography``
# ---------------------------------------------------------------------------

#: Line colour of the selected regions' outline.
SELECTED = "#0b0b0b"


def _base(figure: go.Figure, title: str) -> go.Figure:
    """Fit the map to its regions, hide the world around them, set the title."""
    figure.update_geos(fitbounds="locations", visible=False, projection_type="mercator")
    figure.update_layout(
        title=title, margin={"t": 50, "l": 0, "r": 0, "b": 0}, legend_title_text=""
    )
    return figure


def _outline(table: pl.DataFrame, axis: str, selected: Sequence) -> dict:
    """Return the regions' outline: thick for the selected ones."""
    keys = table[axis].to_list()
    return {
        "color": ["#0b0b0b" if k in selected else "white" for k in keys],
        "width": [2.5 if k in selected else 0.6 for k in keys],
    }


def _choropleth(
    table: pl.DataFrame,
    axis: str,
    z: list,
    selected: Sequence,
    geography: Geography,
    **kwargs: object,
) -> go.Choropleth:
    """Return the regions coloured by ``z`` (empty where ``z`` is missing); clicking one returns its key."""
    trace = go.Choropleth(
        geojson=geography.shapes,
        featureidkey="id",
        locations=table[axis].to_list(),
        z=z,
        customdata=table[axis].to_list(),
        marker_line=_outline(table, axis, selected),
        **kwargs,
    )
    return trace


def map_colour(
    table: pl.DataFrame,
    axis: str,
    title: str,
    *,
    geography: Geography,
    selected: Sequence = (),
    reference: float | None = None,
    fmt: str = ".1%",
) -> go.Figure:
    """Return the regions coloured by ``value`` (``compute.regional``); with ``reference``, by the gap to it."""
    if table.is_empty():
        return message(EMPTY)
    values = table["value"]
    if reference is None:
        z, scale, mid = values.to_list(), "Blues", None
        hover = f"%{{location}}: %{{z:{fmt}}}<extra></extra>"
    else:
        z, scale, mid = (values - reference).to_list(), "RdBu_r", 0.0
        hover = f"%{{location}}: %{{z:+{fmt.lstrip('+')}}} against {geography.total}<extra></extra>"
    trace = _choropleth(
        table,
        axis,
        z,
        selected,
        geography,
        colorscale=scale,
        zmid=mid,
        hovertemplate=hover,
        colorbar={"tickformat": fmt},
    )
    return _base(go.Figure(trace), title)


def map_circles(
    table: pl.DataFrame,
    axis: str,
    title: str,
    *,
    geography: Geography,
    selected: Sequence = (),
    fmt: str = ".1%",
) -> go.Figure:
    """Return a circle per region at its centre: area = ``count``, colour = ``value``."""
    if table.is_empty():
        return message(EMPTY)
    centres = geography.centres
    keys = table[axis].to_list()
    base = _choropleth(
        table,
        axis,
        [0] * len(keys),
        selected,
        geography,
        colorscale=[[0, "#e1e0d9"], [1, "#e1e0d9"]],
        showscale=False,
        hoverinfo="skip",
    )
    size = (table["count"] / table["count"].max()).sqrt() * 45
    circles = go.Scattergeo(
        lon=[centres[k][0] for k in keys],
        lat=[centres[k][1] for k in keys],
        customdata=keys,
        # d3 and Python agree on the common formats (".1%", ",.0f")
        text=[
            f"{k}: {format(v, fmt)}, {c:,} counts" if v is not None else f"{k}: too few"
            for k, v, c in table.select(axis, "value", "count").iter_rows()
        ],
        hoverinfo="text",
        # a region without a value (too few, or a step left none) is not coloured: NaN
        marker={
            "size": size.to_list(),
            "color": table["value"].fill_null(float("nan")).to_list(),
            "colorscale": "Blues",
            "line": {"color": "white", "width": 1},
            "colorbar": {"tickformat": fmt},
            "sizemode": "diameter",
        },
    )
    return _base(go.Figure([base, circles]), title)


def map_bars(
    bands: pl.DataFrame,
    axis: str,
    title: str,
    *,
    geography: Geography,
    selected: Sequence = (),
) -> go.Figure:
    """Return small bars at each region's centre: the share in each band (``compute.regional_bands``).

    The bars' spacing and height are scaled to the geography's extent.
    """
    if bands.is_empty():
        return message(EMPTY)
    centres = geography.centres
    lons, lats = zip(*centres.values(), strict=True)
    gap, full = 0.011 * (max(lons) - min(lons)), 0.18 * (max(lats) - min(lats))
    keys = bands[axis].unique(maintain_order=True).to_list()
    regions = pl.DataFrame({axis: keys})
    base = _choropleth(
        regions,
        axis,
        [0] * len(keys),
        selected,
        geography,
        colorscale=[[0, "#f0efec"], [1, "#f0efec"]],
        showscale=False,
        hoverinfo="skip",
    )
    traces = [base]
    labels = bands["band"].unique(maintain_order=True).to_list()
    colours = ["#e34948", "#898781", "#1baf7a", "#2a78d6", "#eda100"]
    for n, label in enumerate(labels):
        rows = bands.filter(pl.col("band") == label)
        lon, lat, text = [], [], []
        for key, share in rows.select(axis, "share").iter_rows():
            x, y = centres[key]
            x += (n - (len(labels) - 1) / 2) * gap  # side by side
            lon += [x, x, None]
            lat += [y, y + share * full, None]
            text += [f"{key}: {label} {share:.0%}"] * 3
        traces.append(
            go.Scattergeo(
                lon=lon,
                lat=lat,
                mode="lines",
                line={"width": 5, "color": colours[n % len(colours)]},
                name=label,
                text=text,
                hoverinfo="text",
            )
        )
    return _base(go.Figure(traces), title)


def map_tiles(
    series: pl.DataFrame,
    latest: pl.DataFrame,
    axis: str,
    title: str,
    *,
    geography: Geography,
    selected: Sequence = (),
    fmt: str = ".1%",
) -> go.Figure:
    """Return a square per region on the geography's tile grid with its time series inside.

    The colour is ``value`` in the latest month (``latest``); ``series`` holds date,
    region and value.
    """
    values = dict(latest.select(axis, "value").iter_rows())
    known = [v for v in values.values() if v is not None]
    if series.is_empty() or not known:
        return message(EMPTY)
    figure = go.Figure()
    tiles = geography.tiles
    lo, hi = series["value"].min(), series["value"].max()
    if lo is None:
        return message(EMPTY)
    span = (hi - lo) or 1.0  # ty: ignore[unsupported-operator]  # polars types Series.min as any literal; the values are floats
    keys = [k for k in tiles if k in values]
    vmin, vmax = min(known), max(known)
    # white ink on the darker squares
    ink = {
        k: "white"
        if values[k] is not None and (values[k] - vmin) / ((vmax - vmin) or 1) > 0.6
        else "#0b0b0b"
        for k in keys
    }
    for key in keys:
        # the square in axis units, so the time series inside fits it
        col, row = tiles[key]
        value = values[key]
        colour = (
            "#e1e0d9"
            if value is None
            else sample_colorscale("Blues", (value - vmin) / ((vmax - vmin) or 1))[0]
        )
        figure.add_shape(
            type="rect", x0=col - 0.46, x1=col + 0.46, y0=-row - 0.46, y1=-row + 0.46, fillcolor=colour,
            line={"color": SELECTED if key in selected else "white", "width": 3 if key in selected else 1}, layer="below",
        )  # fmt: skip
        figure.add_annotation(
            x=col - 0.42,
            y=-row + 0.42,
            text=key,
            showarrow=False,
            xanchor="left",
            yanchor="top",
            font={"size": 11, "color": ink[key]},
        )
    # invisible points at the centres: hover, click and the colour bar
    figure.add_trace(
        go.Scatter(
            x=[tiles[k][0] for k in keys],
            y=[-tiles[k][1] for k in keys],
            mode="markers",
            marker={
                "size": 40,
                "opacity": 0.01,
                "color": [
                    float("nan") if values[k] is None else values[k] for k in keys
                ],
                "colorscale": "Blues",
                "cmin": vmin,
                "cmax": vmax,
                "colorbar": {"tickformat": fmt},
            },
            customdata=keys,
            hovertemplate=f"%{{customdata}}: %{{marker.color:{fmt}}}<extra></extra>",
        )
    )
    for key in keys:
        one = series.filter((pl.col(axis) == key) & pl.col("value").is_not_null()).sort(
            "date"
        )
        n = max(one.height - 1, 1)
        col, row = tiles[key]
        figure.add_trace(
            go.Scatter(
                x=[col - 0.38 + 0.76 * i / n for i in range(one.height)],
                y=[-row - 0.3 + 0.55 * (v - lo) / span for v in one["value"].to_list()],
                mode="lines",
                line={"color": ink[key], "width": 1},
                customdata=[key] * one.height,
                hoverinfo="skip",
                showlegend=False,
            )
        )
    columns, rows = max(c for c, _ in tiles.values()), max(r for _, r in tiles.values())
    figure.update_xaxes(visible=False, range=[-0.6, columns + 0.6])
    figure.update_yaxes(visible=False, scaleanchor="x", range=[-rows - 0.6, 0.6])
    figure.update_layout(
        title=title,
        showlegend=False,
        margin={"t": 50, "l": 0, "r": 0, "b": 0},
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def _arc(
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    bend: float = 0.2,
    points: int = 16,
) -> tuple[list, list]:
    """Return a curved path from ``start`` to ``end`` (lon, lat), bent to the left of its direction.

    A flow and its reverse bend to opposite sides, so both stay visible.
    """
    (x0, y0), (x1, y1) = start, end
    # control point: the middle, moved sideways by ``bend`` times the distance
    cx, cy = (x0 + x1) / 2 - bend * (y1 - y0), (y0 + y1) / 2 + bend * (x1 - x0)
    t = np.linspace(0, 1, points)
    lon = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t**2 * x1
    lat = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t**2 * y1
    return lon.tolist(), lat.tolist()


def map_flows(
    flows: pl.DataFrame,
    net: pl.DataFrame,
    axis: str,
    title: str,
    *,
    geography: Geography,
    top: int = 30,
    selected: Sequence = (),
) -> go.Figure:
    """Return the largest flows between regions as curved arrows over the regions' net inflow.

    Width and arrowhead grow with ``count``; ``net`` holds the region and ``net``, its
    inflow less its outflow.
    """
    if net.is_empty():
        return message(EMPTY)
    centres = geography.centres
    base = _choropleth(
        net, axis, net["net"].to_list(), selected, geography, colorscale="RdBu_r", zmid=0.0,
        hovertemplate="%{location}: net %{z:+,}<extra></extra>", colorbar={"title": "net inflow"},
    )  # fmt: skip
    traces = [base]
    largest = flows.head(top)
    widest = largest["count"].max() or 1
    for origin, destination, count in largest.select(
        "origin", "destination", "count"
    ).iter_rows():
        lon, lat = _arc(centres[origin], centres[destination])
        width = 1 + 7 * count / widest
        # an arrowhead on the last point, pointing along the path (``angleref="previous"``)
        heads = [0] * (len(lon) - 1) + [6 + 3 * width]
        traces.append(
            go.Scattergeo(
                lon=lon, lat=lat, mode="lines+markers",
                line={"width": width, "color": "rgba(42,120,214,0.6)"},
                marker={"symbol": "arrow", "angleref": "previous", "size": heads, "color": "#185fa5"},
                text=f"{origin} → {destination}: {count:,}", hoverinfo="text", showlegend=False,
            )
        )  # fmt: skip
    return _base(go.Figure(traces), title)


def map_matrix(pairs: pl.DataFrame, title: str, *, labels: dict) -> go.Figure:
    """Return every pair of regions as a matrix: rows the origin, columns the destination.

    ``pairs`` is ``compute.flows(..., within=True)``; the colour is the count on a log
    scale (staying within the region dominates otherwise), the hover the count.
    """
    if pairs.is_empty():
        return message(EMPTY)
    keys = list(labels)
    counts = {
        (o, d): c
        for o, d, c in pairs.select("origin", "destination", "count").iter_rows()
    }
    z = [[counts.get((o, d), 0) for d in keys] for o in keys]
    figure = go.Figure(
        go.Heatmap(
            z=np.log10(np.maximum(z, 1)),
            x=keys,
            y=keys,
            customdata=z,
            colorscale="Blues",
            hovertemplate="%{y} → %{x}: %{customdata:,}<extra></extra>",
            colorbar={
                "title": "count",
                "tickvals": [0, 1, 2, 3, 4, 5],
                "ticktext": ["1", "10", "100", "1k", "10k", "100k"],
            },
        )
    )
    figure.update_yaxes(autorange="reversed", scaleanchor="x")
    figure.update_xaxes(side="top")
    figure.update_layout(title=f"{title} (rows: from, columns: to)", margin={"t": 90})
    return figure


def map_sankey(
    flows: pl.DataFrame, title: str, *, labels: dict, top: int = 40
) -> go.Figure:
    """Return the ``top`` flows between regions as a Sankey diagram: origins left, destinations right."""
    if flows.is_empty():
        return message(EMPTY)
    largest = flows.head(top)
    origins = largest["origin"].unique(maintain_order=True).to_list()
    destinations = largest["destination"].unique(maintain_order=True).to_list()
    nodes = [f"{labels.get(k, k)} (from)" for k in origins] + [
        f"{labels.get(k, k)} (to)" for k in destinations
    ]
    figure = go.Figure(
        go.Sankey(
            node={"label": nodes, "pad": 8, "thickness": 12, "color": "#85b7eb"},
            link={
                "source": [origins.index(o) for o in largest["origin"].to_list()],
                "target": [
                    len(origins) + destinations.index(d)
                    for d in largest["destination"].to_list()
                ],
                "value": largest["count"].to_list(),
                "color": "rgba(42,120,214,0.3)",
            },
        )
    )
    figure.update_layout(title=title, margin={"t": 50})
    return figure


# ---------------------------------------------------------------------------
# Fan, heatmap, scatter, waterfall
# ---------------------------------------------------------------------------


def heatmap(
    table: pl.DataFrame,
    x: str,
    y: str,
    z: str,
    title: str,
    *,
    y_label: str = "",
    z_format: str = ".1%",
    y_format: str | None = None,
) -> go.Figure:
    """Return ``z`` as colour over ``x`` (columns) and ``y`` (rows: numbers in order, labels in the table's order)."""
    if table.is_empty():
        return message(EMPTY)
    rows = table[y].unique(maintain_order=True).to_list()
    numeric = isinstance(rows[0], float)
    if numeric:
        rows = sorted(rows)
    wide = table.pivot(on=y, index=x, values=z).sort(x)
    figure = go.Figure(
        go.Heatmap(
            x=wide[x].to_list(),
            y=rows,
            z=[wide[str(r)].to_list() for r in rows],
            colorscale="Blues",
            colorbar={"tickformat": z_format},
            hovertemplate=f"%{{x}}, %{{y}}: %{{z:{z_format}}}<extra></extra>",
        )
    )
    figure.update_yaxes(
        title=y_label,
        autorange=True if numeric else "reversed",
        tickformat=y_format if numeric else None,
    )
    figure.update_layout(title=title, margin={"t": 60})
    return figure


def scatter(
    table: pl.DataFrame, title: str, *, x_label: str, y_label: str, fmt: str = ".1%"
) -> go.Figure:
    """Return each group as a dot (``compute.level_and_change``): x the value, y its change, size the count."""
    if table.is_empty():
        return message(EMPTY)
    change = f"+{finer(fmt).lstrip('+')}"
    size = (table["count"] / table["count"].max()).sqrt() * 40 + 6
    figure = go.Figure(
        go.Scatter(
            x=table["value"].to_list(),
            y=table["change"].to_list(),
            mode="markers+text",
            text=table["series"].to_list(),
            textposition="top center",
            marker={
                "size": size.to_list(),
                "color": "rgba(42,120,214,0.55)",
                "line": {"color": "white", "width": 1},
            },
            hovertemplate=f"%{{text}}: %{{x:{fmt}}}, change %{{y:{change}}}<extra></extra>",
        )
    )
    figure.add_hline(y=0, line={"color": "#888780", "width": 1})
    figure.update_xaxes(title=x_label, tickformat=fmt)
    figure.update_yaxes(title=y_label, tickformat=change)
    figure.update_layout(title=title, margin={"t": 60})
    return figure


def waterfall(
    parts: pl.DataFrame, labels: Mapping, title: str, *, fmt: str = ".1%"
) -> go.Figure:
    """Return one month's parts (``compute.parts_in_month``) as steps from zero to their total."""
    if parts.is_empty():
        return message(EMPTY)
    names = [labels.get(p, p) for p in parts["part"].to_list()]
    values = parts["contribution"].to_list()
    figure = go.Figure(
        go.Waterfall(
            x=[*names, "Total"],
            y=[*values, sum(values)],
            measure=["relative"] * len(values) + ["total"],
            texttemplate=f"%{{y:+{fmt.lstrip('+')}}}",
            increasing={"marker": {"color": "#1baf7a"}},
            decreasing={"marker": {"color": "#e34948"}},
            totals={"marker": {"color": "#185fa5"}},
        )
    )
    figure.update_yaxes(tickformat=fmt)
    figure.update_layout(title=title, margin={"t": 60}, showlegend=False)
    return figure


# ---------------------------------------------------------------------------
# Representations of one period's distribution, groups, comparisons
# ---------------------------------------------------------------------------


def curves(
    table: pl.DataFrame,
    x: str,
    y: str,
    title: str,
    *,
    x_label: str = "",
    x_format: str = ".1%",
    y_format: str = ".1%",
    diagonal: bool = False,
) -> go.Figure:
    """Return one curve per ``series`` (a CDF, a Lorenz curve, quantile curves); ``diagonal``: the line of equality."""
    figure = lines(table, x, y, title, x_label=x_label)
    if diagonal and not table.is_empty():
        figure.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line={"color": REFERENCE, "dash": "dot"},
                name="equality",
            )
        )
    figure.update_xaxes(tickformat=x_format)
    figure.update_yaxes(tickformat=y_format)
    return figure


def ridges(
    curve: pl.DataFrame,
    peaks: pl.DataFrame,
    title: str,
    axis_label: str,
    *,
    fmt: str = ".1%",
    overlap: float = 1.5,
) -> go.Figure:
    """Return one density per ``series``, stacked as ridges (``compute.density``), each with its mode and half-width marked.

    ``overlap``: how far a ridge reaches into the one above, in ridge spacings.
    """
    if curve.is_empty():
        return message(EMPTY)
    names = curve["series"].unique(maintain_order=True).to_list()
    peak = curve["density"].max() or 1.0
    scale = overlap / peak  # ty: ignore[unsupported-operator]  # polars types Series.max as any literal; the density is a float
    figure = go.Figure()
    colours = px.colors.qualitative.Plotly
    for n, name in enumerate(reversed(names)):
        one = curve.filter(pl.col("series") == name).sort("x")
        base = float(n)
        colour = colours[(len(names) - 1 - n) % len(colours)]
        figure.add_trace(
            go.Scatter(
                x=one["x"].to_list(),
                y=[base] * one.height,
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=one["x"].to_list(), y=(base + one["density"] * scale).to_list(), fill="tonexty", line={"color": colour, "width": 1.5},
                name=name, customdata=one["density"].to_list(), hovertemplate=f"{name}: %{{x:{fmt}}}<extra></extra>",
            )
        )  # fmt: skip
        mark = peaks.filter(pl.col("series") == name)
        if not mark.is_empty():
            mode = mark["mode"][0]
            figure.add_trace(
                go.Scatter(
                    x=[mode],
                    y=[base],
                    mode="markers",
                    marker={"symbol": "line-ns-open", "size": 14, "color": colour},
                    showlegend=False,
                    hovertemplate=f"{name}: mode %{{x:{fmt}}}<extra></extra>",
                )
            )
    figure.update_yaxes(
        tickvals=list(range(len(names))), ticktext=list(reversed(names)), showgrid=False
    )
    figure.update_xaxes(title=axis_label, tickformat=fmt)
    figure.update_layout(title=title, showlegend=False, margin={"t": 60})
    return figure


def boxes(
    table: pl.DataFrame, title: str, axis_label: str, *, fmt: str = ".1%"
) -> go.Figure:
    """Return one box per ``series`` from binned quartiles, whiskers and mean (``compute.boxplot``)."""
    if table.is_empty():
        return message(EMPTY)
    figure = go.Figure()
    for row in table.iter_rows(named=True):
        figure.add_trace(
            go.Box(
                x=[row["series"]], name=row["series"], q1=[row["Q1"]], median=[row["Q2"]], q3=[row["Q3"]],
                lowerfence=[row["whislo"]], upperfence=[row["whishi"]], mean=[row["mean"]], boxmean=True,
                marker_color="#2a78d6",
            )
        )  # fmt: skip
    figure.update_xaxes(type="category")  # a group named by a number is no position
    figure.update_yaxes(title=axis_label, tickformat=fmt)
    figure.update_layout(title=title, showlegend=False, margin={"t": 60})
    return figure


def histogram_bars(
    table: pl.DataFrame, axis: str, title: str, axis_label: str, *, fmt: str = ".1%"
) -> go.Figure:
    """Return bins of any width as bars whose area is their share (``compute.bins``): height the share per unit of the axis."""
    finite = table.filter(pl.col("density").is_not_null())
    if finite.is_empty():
        return message(EMPTY)
    lo, hi = finite[f"{axis}_lo"], finite[f"{axis}_hi"]
    figure = go.Figure(
        go.Bar(
            x=((lo + hi) / 2).to_list(), y=finite["density"].to_list(), width=(hi - lo).to_list(), customdata=finite.select("share", "mean").rows(),
            marker={"color": "rgba(42,120,214,0.6)", "line": {"color": "white", "width": 1}},
            hovertemplate=f"%{{x:{fmt}}}: share %{{customdata[0]:.1%}}, mean %{{customdata[1]:{fmt}}}<extra></extra>",
        )
    )  # fmt: skip
    open_share = table.filter(pl.col("density").is_null())["share"].sum()
    if open_share:
        title = f"{title}; {open_share:.1%} in the open outer bins"
    figure.update_xaxes(title=axis_label, tickformat=fmt)
    figure.update_yaxes(title="share per unit")
    figure.update_layout(title=title, bargap=0, margin={"t": 60})
    return figure


def group_bars(table: pl.DataFrame, title: str, *, fmt: str = ".1%") -> go.Figure:
    """Return statistics per group as horizontal bars (``compute.cards_by_group``), the groups in their order; several statistics side by side."""
    if table.is_empty():
        return message(EMPTY)
    names = (
        table["statistic"].unique(maintain_order=True).to_list()
        if "statistic" in table.columns
        else [None]
    )
    bars = []
    for i, name in enumerate(names):
        one = table if name is None else table.filter(pl.col("statistic") == name)
        bars.append(
            go.Bar(
                x=one["value"].to_list(), y=one["series"].to_list(), orientation="h", customdata=one["count"].to_list(), name=name,
                marker_color=MARKS[(i + 1) % len(MARKS)] if len(names) > 1 else "#2a78d6",
                hovertemplate=f"{name or ''} %{{y}}: %{{x:{fmt}}} (%{{customdata:,}})<extra></extra>",
            )
        )  # fmt: skip
    figure = go.Figure(bars)
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(tickformat=fmt)
    groups = table["series"].n_unique()
    figure.update_layout(
        title=title,
        margin={"t": 60},
        barmode="group",
        showlegend=len(names) > 1,
        height=max(300, 28 * groups * max(1, len(names) * 0.6) + 120),
    )
    return figure


def change_bars(
    table: pl.DataFrame, title: str, axis_label: str, *, fmt: str = ".1%"
) -> go.Figure:
    """Return each bin's share now and then (``compute.change_of_shares``): the change as bars, both shares as steps."""
    if table.is_empty():
        return message(EMPTY)
    x = table["x"].to_list()
    colours = ["#1baf7a" if c >= 0 else "#e34948" for c in table["change"].to_list()]
    figure = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.06
    )
    figure.add_trace(
        go.Scatter(
            x=x,
            y=table["share_ref"].to_list(),
            line_shape="hvh",
            line={"color": REFERENCE},
            name="then",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=x,
            y=table["share"].to_list(),
            line_shape="hvh",
            line={"color": "#185fa5"},
            name="now",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=x,
            y=table["change"].to_list(),
            marker_color=colours,
            name="change",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    figure.update_yaxes(tickformat=".1%")
    figure.update_xaxes(tickformat=fmt, title=axis_label, row=2, col=1)
    figure.update_layout(title=title, margin={"t": 60}, bargap=0)
    return figure


def table_figure(table: pl.DataFrame, title: str, *, note: str = "") -> go.Figure:
    """Return a table as a figure (the histogram's description), with a note under the title."""
    if table.is_empty():
        return message(EMPTY)
    cells = [
        [("" if v is None else str(v)) for v in table[c].to_list()]
        for c in table.columns
    ]
    figure = go.Figure(
        go.Table(
            header={"values": table.columns, "align": "left", "fill_color": "#f1f1f1"},
            cells={"values": cells, "align": "left"},
        )
    )
    figure.update_layout(
        title=f"{title}<br><sup>{note}</sup>" if note else title,
        margin={"t": 70, "l": 10, "r": 10, "b": 10},
    )
    return figure


# ---------------------------------------------------------------------------
# The distribution charts: the tables of binstats.prep_<kind>_plot, as binstats.charts draws them
# ---------------------------------------------------------------------------

DAY_MS = 86_400_000
#: The background of the distribution charts: white, as matplotlib draws them.
WHITE = {
    "plot_bgcolor": "white",
    "xaxis": {"gridcolor": "#e5e5e5"},
    "yaxis": {"gridcolor": "#e5e5e5", "zerolinecolor": "#888780"},
}


def _rgba(colour: str, alpha: float | None = None) -> str:
    """Return ``#rrggbb[aa]`` as ``rgba(...)``; ``alpha`` replaces the colour's own."""
    hex_ = colour.lstrip("#")
    r, g, b = (int(hex_[i : i + 2], 16) for i in (0, 2, 4))
    a = (
        alpha
        if alpha is not None
        else (int(hex_[6:8], 16) / 255 if len(hex_) == 8 else 1.0)
    )
    return f"rgba({r},{g},{b},{a:.3f})"


def chart_fan(table: pl.DataFrame, title: str, *, fmt: str = ".1%") -> go.Figure:
    """Return a fan chart (``binstats.prep_fan_plot``): each band from ``floor`` to ``value``, the median a line."""
    if table.is_empty():
        return message(EMPTY)
    figure = go.Figure()
    for label in table["label"].unique(maintain_order=True).to_list():
        band = table.filter(pl.col("label") == label).sort("x")
        x = band["x"].to_list()
        if band["q_lo"][0] == band["q_hi"][0]:  # the median
            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=band["value"].to_list(),
                    line={"color": _rgba(band["color"][0], 1.0), "width": 2},
                    name=label,
                )
            )
            continue
        figure.add_trace(
            go.Scatter(
                x=x,
                y=band["floor"].to_list(),
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=x,
                y=band["value"].to_list(),
                line={"width": 0},
                fill="tonexty",
                fillcolor=_rgba(band["color"][0]),
                name=label,
            )
        )
    figure.update_yaxes(tickformat=fmt)
    figure.update_layout(title=title, margin={"t": 60}, **WHITE)
    return figure


def chart_bars(
    table: pl.DataFrame, title: str, *, y_format: str = ".0%", legend: bool = True
) -> go.Figure:
    """Return segments from ``floor`` to ``value`` over ``[x, x + width)`` (``prep_shares_plot``, ``prep_heatmap_plot``): one trace per ``label``.

    Shares stack (or diverge around the pivot) per period; a heatmap's cells are the
    bins, their colour's opacity the density.
    """
    if table.is_empty():
        return message(EMPTY)
    dated = table["x"].dtype.is_temporal()
    figure = go.Figure()
    for label in table["label"].unique(maintain_order=True).to_list():
        one = table.filter(pl.col("label") == label)
        width = (
            [w * DAY_MS for w in one["width"].to_list()]
            if dated
            else one["width"].to_list()
        )
        figure.add_trace(
            go.Bar(
                x=one["x"].to_list(), y=one["dist"].to_list(), base=one["floor"].to_list(), width=width, offset=0,
                marker={"color": [_rgba(c) for c in one["color"].to_list()], "line": {"width": 0}}, name=str(label),
                hovertemplate=f"{label}<br>%{{x}}: %{{y:{y_format}}}<extra></extra>", showlegend=legend,
            )
        )  # fmt: skip
    figure.update_yaxes(tickformat=y_format)
    figure.update_layout(
        title=title, margin={"t": 60}, barmode="overlay", bargap=0, **WHITE
    )
    return figure


def chart_ridge(table: pl.DataFrame, title: str, *, fmt: str = ".1%") -> go.Figure:
    """Return a ridgeline (``binstats.prep_ridge_plot``): each line's curve from its baseline ``floor`` to ``value``, labelled on the y axis; one colour per group."""
    if table.is_empty():
        return message(EMPTY)
    figure = go.Figure()
    shown = set()
    ticks: dict[float, str] = {}
    # draw the lines from the top down, so that a lower line's curve covers the one above
    keys = table.select("row", "group").unique(maintain_order=True)
    order = keys.join(
        table.group_by("row", "group").agg(pl.col("floor").first()), on=["row", "group"]
    ).sort("floor", descending=True)
    for row, group, floor in order.iter_rows():
        one = table.filter((pl.col("row") == row) & (pl.col("group") == group)).sort(
            "x"
        )
        x, label, colour = one["x"].to_list(), one["label"][0], one["color"][0]
        ticks[floor] = str(label)
        figure.add_trace(
            go.Scatter(
                x=x,
                y=one["floor"].to_list(),
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=x, y=one["value"].to_list(), fill="tonexty", fillcolor=_rgba(colour, 0.55), line={"color": _rgba(colour, 1.0), "width": 1},
                name=str(group), legendgroup=str(group), showlegend=group not in shown and keys["group"].n_unique() > 1,
                hovertemplate=f"{label} · {group}<br>%{{x:{fmt}}}<extra></extra>",
            )
        )  # fmt: skip
        shown.add(group)
    figure.update_xaxes(tickformat=fmt)
    figure.update_yaxes(
        tickvals=list(ticks), ticktext=list(ticks.values()), showgrid=False
    )
    figure.update_layout(
        title=title, margin={"t": 60}, height=max(400, 22 * len(ticks) + 140), **WHITE
    )
    return figure
