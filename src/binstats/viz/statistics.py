"""Statistics per group, each a ``spec.Statistic`` built on binstats.

Every constructor returns a ``Statistic`` whose ``func(h, by, context)`` gives the
columns of ``by`` and ``value``. A statistic with parameters declares them as controls
(``Statistic.controls``), read from ``context.param``; one built on a range of the axis
(a core, the untrimmed part, a band) says which (``Statistic.region``), so the
distribution shows what it captures. ``standard()`` is the set every distribution page
offers; ``app.build(statistics=...)`` adds, replaces or drops some for every page, and a
page adds or replaces its own by key (``Distribution.statistics``).
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import polars as pl

from . import _core as binstats
from .spec import PERCENT, Context, Control, Distribution, Page, Statistic

#: The probabilities the quantile sliders mark.
QUANTILE_MARKS = {q: f"{q:.0%}" for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
#: The standard deviation of a normal distribution per median absolute deviation.
MAD_SCALE = 1.4826
#: The most points of the density on which a core is found.
CORE_POINTS = 2000


def _value(table: pl.DataFrame, column: str) -> pl.DataFrame:
    """Return a binstats result with its statistic renamed to ``value``."""
    return table.rename({column: "value"})


def _keys(h: pl.DataFrame, by: list[str]) -> list[str]:
    """Return the columns of the axes ``by``."""
    return [c for axis in by for c in binstats.schema(h).axes[axis].columns]


def _options(context: Context) -> dict:
    """Return the keyword arguments binstats' binned statistics take from the context."""
    return {"weight": context.weight, "tail": context.tail, "spread": context.spread}


def _join(left: pl.DataFrame, right: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """Join two tables of one row per group on the group's columns (side by side without groups)."""
    return (
        left.join(right, on=keys, nulls_equal=True)
        if keys
        else pl.concat([left, right], how="horizontal")
    )


def _pair(
    context: Context, key: str, default: tuple[float, float]
) -> tuple[float, float]:
    """Return a range control's two values, ascending."""
    lower, upper = sorted(float(v) for v in context.param(key, default))[:2]
    return lower, upper


def _quantiles(
    h: pl.DataFrame, by: list[str], context: Context, lower: float, upper: float
) -> pl.DataFrame:
    """Return two quantiles per group as ``lower`` and ``upper``."""
    keys = _keys(h, by)
    table = binstats.quantile(
        h, context.axis, [lower, upper], by=by, **_options(context)
    )
    at = {
        name: table.filter((pl.col("q") - q).abs() < 1e-12).select(
            *keys, pl.col("value").alias(name)
        )
        for name, q in (("lower", lower), ("upper", upper))
    }
    return _join(at["lower"], at["upper"], keys)


def _parts(
    h: pl.DataFrame, by: list[str], group: str, part: pl.Expr, base: pl.Expr | None
) -> pl.DataFrame:
    """Return each group's part of a sum over groups: ``part`` per group, over ``base`` summed over the groups (None: the part as it is), by ``by``."""
    keys, groups = _keys(h, by), _keys(h, [group])
    parts = h.group_by([*keys, *groups]).agg(
        part=part, **({"base": base} if base is not None else {})
    )
    if base is None:
        return parts.select(*keys, *groups, contribution=pl.col("part"))
    totals = (
        parts.group_by(keys).agg(all=pl.col("base").sum())
        if keys
        else parts.select(all=pl.col("base").sum())
    )
    joined = (
        parts.join(totals, on=keys, nulls_equal=True)
        if keys
        else parts.join(totals, how="cross")
    )
    return joined.select(
        *keys,
        *groups,
        contribution=pl.when(pl.col("all") != 0).then(pl.col("part") / pl.col("all")),
    )


def _constant(
    h: pl.DataFrame, by: list[str], lower: float, upper: float
) -> pl.DataFrame:
    """Return the same range for every group."""
    keys = _keys(h, by)
    if not keys:
        return pl.DataFrame({"lower": [lower], "upper": [upper]})
    return (
        h.select(keys)
        .unique(maintain_order=True)
        .with_columns(lower=pl.lit(lower, pl.Float64), upper=pl.lit(upper, pl.Float64))
    )


def _around(
    centre: pl.DataFrame, scale: pl.DataFrame, keys: list[str], k: float
) -> pl.DataFrame:
    """Return ``value`` of ``centre`` plus and minus ``k`` times ``value`` of ``scale`` as ``lower`` and ``upper``."""
    both = _join(centre, scale.rename({"value": "scale"}), keys)
    return both.select(
        *keys,
        lower=pl.col("value") - k * pl.col("scale"),
        upper=pl.col("value") + k * pl.col("scale"),
    )


# ---------------------------------------------------------------------------
# Quantiles
# ---------------------------------------------------------------------------


def _quantile_parts(q: float | None) -> Callable[..., pl.DataFrame]:
    """Return the decomposition of a quantile's change (``binstats.decompose_quantile``, or its Shapley version); None: the slider's middle handle."""

    def decompose(
        h: pl.DataFrame,
        context: Context,
        *,
        group: str,
        along: str,
        ref: object,
        shapley: bool = False,
    ) -> pl.DataFrame:
        at = _middle(_probabilities(context)) if q is None else q
        options = {"weight": context.weight, "tail": context.tail}
        if shapley:
            table = binstats.decompose_quantile_shapley(
                h, context.axis, at, along=along, ref=ref, groups=[group], **options
            )
            return table.rename({f"composition_{group}": "composition"})
        return binstats.decompose_quantile(
            h,
            context.axis,
            at,
            along=along,
            ref=ref,
            group=group,
            spread=context.spread,
            **options,
        )

    return decompose


def quantile(q: float, label: str | None = None) -> Statistic:
    """Return the quantile ``q`` of the axis (``binstats.quantile``); its change decomposes (``binstats.decompose_quantile``)."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return binstats.quantile(h, context.axis, q, by=by, **_options(context))

    names = {0.5: "Median"}
    return Statistic(
        label or names.get(q, f"{q:.0%} quantile"),
        func,
        of_axis=True,
        decompose=_quantile_parts(q),
        location=True,
    )


def _probabilities(context: Context) -> tuple[float, ...]:
    """Return the slider's handles as sorted probabilities, rounded to its step (none: the median)."""
    value = context.param("q", (0.5,))
    values = value if isinstance(value, list | tuple) else [value]
    return tuple(sorted({round(float(v), 2) for v in values})) or (0.5,)


def _middle(qs: tuple[float, ...]) -> float:
    """Return the middle handle."""
    return qs[len(qs) // 2]


def quantile_at(label: str = "Quantiles (slider)") -> Statistic:
    """Return the quantiles the statistic's slider is set to, as an equalizer: several handles on one bar, each a series (``P10``, …); one value: the middle handle."""

    def probabilities(context: Context) -> tuple[float, ...]:
        qs = _probabilities(context)
        return (_middle(qs),) if context.single else qs

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        qs = probabilities(context)
        table = binstats.quantile(h, context.axis, list(qs), by=by, **_options(context))
        if len(qs) == 1:
            return table.drop("q")
        return table.with_columns(
            part=pl.format("P{}", (pl.col("q") * 100).round(0).cast(pl.Int64))
        ).drop("q")

    def name(context: Context) -> str:
        qs = probabilities(context)
        return f"{qs[0]:.0%} quantile" if len(qs) == 1 else "Quantiles"

    controls = (
        Control(
            "q",
            "Quantiles (drag the handles)",
            "range",
            (0.1, 0.5, 0.9),
            min=0.01,
            max=0.99,
            step=0.01,
            marks=QUANTILE_MARKS,
        ),
        Control(
            "handles", "Number of quantiles", "number", 3, min=1, max=9, step=1
        ),  # the slider follows it (``callbacks.synced``)
    )
    return Statistic(
        label,
        func,
        of_axis=True,
        decompose=_quantile_parts(None),
        controls=controls,
        name=name,
        location=True,
    )


# ---------------------------------------------------------------------------
# Centres
# ---------------------------------------------------------------------------


def binned_mean(label: str = "Mean") -> Statistic:
    """Return the mean of the axis from its bins (``binstats.mean``; no stored sum needed)."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _value(
            binstats.mean(h, context.axis, by=by, **_options(context)), "mean"
        )

    return Statistic(label, func, of_axis=True, location=True)


def average(variable: str, label: str = "Mean") -> Statistic:
    """Return the mean of a variable from its stored sum, ``sum_<variable>`` over the weight (``binstats.average``); its change decomposes (``binstats.decompose_mean``)."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _value(binstats.average(h, variable, by=by), "average")

    def decompose(
        h: pl.DataFrame,
        context: Context,
        *,
        group: str,
        along: str,
        ref: object,
        shapley: bool = False,
    ) -> pl.DataFrame:
        if shapley:
            table = binstats.decompose_mean_shapley(
                h, variable, along=along, ref=ref, groups=[group]
            )
            return table.rename({f"composition_{group}": "composition"})
        return binstats.decompose_mean(h, variable, along=along, ref=ref, group=group)

    def split(
        h: pl.DataFrame, by: list[str], group: str, context: Context
    ) -> pl.DataFrame:
        return _parts(
            h, by, group, pl.col(f"sum_{variable}").sum(), pl.col("count").sum()
        )

    statistic = Statistic(
        label,
        func,
        of_axis=True,
        needs=frozenset({f"sum_{variable}"}),
        decompose=decompose,
        location=True,
        weighted=False,
        split=split,
    )
    return statistic


def trimmed_mean(trim: float = 0.1, label: str | None = None) -> Statistic:
    """Return the mean without a share of the weight at each end (``binstats.trimmed_mean``); the share is its control."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        table = binstats.trimmed_mean(
            h,
            context.axis,
            float(context.param("trim", trim)),
            by=by,
            **_options(context),
        )
        return _value(table, "trimmed_mean")

    def region(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        at = float(context.param("trim", trim))
        return _quantiles(h, by, context, at, 1 - at)

    def name(context: Context) -> str:
        return (
            label
            or f"Mean trimmed by {float(context.param('trim', trim)):.0%} at each end"
        )

    control = Control(
        "trim",
        "Share cut off at each end",
        "slider",
        trim,
        min=0.01,
        max=0.45,
        step=0.01,
        marks={0.05: "5%", 0.1: "10%", 0.25: "25%"},
    )
    return Statistic(
        label or "Trimmed mean",
        func,
        of_axis=True,
        controls=(control,),
        name=name,
        location=True,
        region=region,
    )


def fenced_mean(k: float = 1.5, label: str | None = None) -> Statistic:
    """Return the mean of the bins within the fences, ``k`` interquartile ranges beyond the quartiles (``binstats.mean`` with ``k``; 1.5: the boxplot's whiskers)."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _value(
            binstats.mean(
                h,
                context.axis,
                by=by,
                k=float(context.param("k", k)),
                **_options(context),
            ),
            "mean",
        )

    def region(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        at = float(context.param("k", k))
        quartiles = _quantiles(h, by, context, 0.25, 0.75)
        iqr = pl.col("upper") - pl.col("lower")
        return quartiles.with_columns(
            lower=pl.col("lower") - at * iqr, upper=pl.col("upper") + at * iqr
        )

    def name(context: Context) -> str:
        return label or f"Mean within the fences ({float(context.param('k', k)):g} IQR)"

    control = Control(
        "k",
        "Fences: interquartile ranges beyond the quartiles",
        "slider",
        k,
        min=0.5,
        max=5.0,
        step=0.25,
        marks={1.5: "1.5", 3.0: "3"},
    )
    return Statistic(
        label or "Mean within the fences",
        func,
        of_axis=True,
        controls=(control,),
        name=name,
        location=True,
        region=region,
    )


def _snapped(
    h: pl.DataFrame, axis: str, lower: float, upper: float
) -> tuple[float, float]:
    """Return a range moved outward to the histogram's bin edges."""
    edges = np.unique(np.r_[h[f"{axis}_lo"].to_numpy(), h[f"{axis}_hi"].to_numpy()])
    low = (
        edges[max(np.searchsorted(edges, lower, side="right") - 1, 0)]  # ty: ignore[invalid-argument-type]  # numpy types the difference of an index as float64; it is an integer
        if np.isfinite(lower)
        else lower
    )
    high = (
        edges[min(np.searchsorted(edges, upper), len(edges) - 1)]
        if np.isfinite(upper)
        else upper
    )
    return float(low), float(high)


def region(
    statistic: Statistic, h: pl.DataFrame, by: list[str], context: Context
) -> pl.DataFrame | None:
    """Return the range of the axis a statistic is built on per group (``Statistic.region``), moved outward to the histogram's bin edges; None without one.

    One rule for every region: whole bins, so a bin lies in or out of it; what is
    shaded on the distribution is what the step "only the range" keeps.
    """
    if statistic.region is None:
        return None
    bounds = statistic.region(h, by, context)
    if h.is_empty() or bounds.is_empty():
        return bounds
    axis = context.axis
    edges = np.unique(np.r_[h[f"{axis}_lo"].to_numpy(), h[f"{axis}_hi"].to_numpy()])
    lower, upper = (
        bounds["lower"].cast(pl.Float64).to_numpy(),
        bounds["upper"].cast(pl.Float64).to_numpy(),
    )
    low = np.where(
        np.isfinite(lower),
        edges[
            np.clip(np.searchsorted(edges, lower, side="right") - 1, 0, len(edges) - 1)
        ],
        lower,
    )
    high = np.where(
        np.isfinite(upper),
        edges[np.clip(np.searchsorted(edges, upper), 0, len(edges) - 1)],
        upper,
    )
    snapped = bounds.with_columns(
        lower=pl.Series(low, dtype=pl.Float64), upper=pl.Series(high, dtype=pl.Float64)
    )
    return snapped


def mean_between(
    lower: float | None = None, upper: float | None = None, label: str | None = None
) -> Statistic:
    """Return the mean of the bins within a fixed range of the axis, a truncated mean (``binstats.mean`` on those bins); the range is its control.

    The range moves outward to the bin edges, so every bin lies in or out of it. Unlike
    a facet, which selects the population, the range selects the values the mean is
    taken over. ``lower`` / ``upper``: None for an open end (the control spans the
    page's display range).
    """

    def bounds(h: pl.DataFrame, context: Context) -> tuple[float, float]:
        chosen = context.param("range", None)
        low, high = (
            sorted(float(v) for v in chosen)[:2]
            if chosen
            else (
                lower if lower is not None else -math.inf,
                upper if upper is not None else math.inf,
            )
        )
        return _snapped(h, context.axis, low, high)

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        low, high = bounds(h, context)
        inside = h.filter(
            (pl.col(f"{context.axis}_lo") >= low)
            & (pl.col(f"{context.axis}_hi") <= high)
        )
        return _value(
            binstats.mean(inside, context.axis, by=by, **_options(context)), "mean"
        )

    def region(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _constant(h, by, *bounds(h, context))

    def name(context: Context) -> str:
        chosen = context.param("range", None)
        if label or not chosen:
            return label or "Mean within a range"
        low, high = sorted(float(v) for v in chosen)[:2]
        return f"Mean within [{low:.3g}, {high:.3g})"

    default = (lower, upper) if lower is not None and upper is not None else None
    control = Control("range", "Range of the axis", "range", default)
    return Statistic(
        label or "Mean within a range",
        func,
        of_axis=True,
        controls=(control,),
        name=name,
        location=True,
        region=region,
    )


def huber(c: float = 1.345, label: str | None = None) -> Statistic:
    """Return the Huber M-estimate of the centre (``binstats.huber``): values beyond ``c`` scales from it count less; ``c`` is its control."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _value(
            binstats.huber(
                h,
                context.axis,
                by=by,
                c=float(context.param("c", c)),
                **_options(context),
            ),
            "huber",
        )

    def region(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        # the values within c scales of the centre count fully; the scale is 1.4826 MAD
        centre = func(h, by, context)
        scale = _value(
            binstats.mad(h, context.axis, by=by, **_options(context)), "mad"
        ).with_columns(pl.col("value") * MAD_SCALE)
        return _around(centre, scale, _keys(h, by), float(context.param("c", c)))

    def name(context: Context) -> str:
        return label or f"Huber centre (c = {float(context.param('c', c)):g})"

    control = Control(
        "c",
        "Tuning constant c (in scales; 1.345: 95% efficiency)",
        "slider",
        c,
        min=0.5,
        max=4.0,
        step=0.05,
        marks={1.0: "1", 1.345: "1.345", 2.0: "2", 3.0: "3"},
    )
    return Statistic(
        label or "Huber centre",
        func,
        of_axis=True,
        controls=(control,),
        name=name,
        location=True,
        region=region,
    )


def _core_edges(
    h: pl.DataFrame,
    by: list[str],
    context: Context,
    k: float,
    *,
    smooth: float | None,
    above: float | None,
    floor: float | None,
    grid: tuple[float, ...] | None,
) -> pl.DataFrame:
    """Return per group the edges of the core: ``mode``, ``lower`` and ``upper``.

    The mode of the smoothed density (``binstats.density``, from ``above`` on), plus and
    minus the half-widths where the density falls to ``exp(-k²/2)`` of its peak
    (``binstats.half_width``): ``k`` standard deviations of a normal distribution. Both
    edges move outward to the histogram's bin edges, so every bin lies in or out of it.
    Where the density does not fall far enough, the upper edge is the last finite
    edge and the lower edge the floor or, without one, the mirrored upper half-width.
    """
    axis, keys = context.axis, _keys(h, by)
    edges = np.unique(np.r_[h[f"{axis}_lo"].to_numpy(), h[f"{axis}_hi"].to_numpy()])
    edges = edges[np.isfinite(edges)]
    if len(edges) < 2:  # nothing left (e.g. a card's population is empty)
        return pl.DataFrame(
            schema={
                **{c: h.schema[c] for c in keys},
                "mode": pl.Float64,
                "lower": pl.Float64,
                "upper": pl.Float64,
            }
        )
    found = h.filter(pl.col(f"{axis}_lo") >= above) if above is not None else h
    if grid is None:
        start = max(edges[0], above) if above is not None else edges[0]
        step = max(float(np.median(np.diff(edges))), (edges[-1] - start) / CORE_POINTS)
        grid = tuple(np.arange(start, edges[-1] + step / 2, step))
    if smooth is None:
        smooth = 4 * float(np.median(np.diff(edges)))
    density = binstats.density(
        found, axis, list(grid), by=by, smooth=smooth, **_options(context)
    )
    width = binstats.half_width(density, axis, math.exp(-(k**2) / 2))
    upper = (pl.col("mode") + pl.col("right")).fill_null(edges[-1])
    if floor is None:
        lower = (pl.col("mode") - pl.col("left").fill_null(pl.col("right"))).fill_null(
            edges[0]
        )
    else:
        lower = pl.max_horizontal(
            (pl.col("mode") - pl.col("left")).fill_null(floor), pl.lit(floor)
        )
    # binstats may return a date as a datetime: back to the histogram's types, to join on them
    width = width.select(
        *[pl.col(c).cast(h.schema[c]) for c in keys], "mode", lower=lower, upper=upper
    )
    snapped = width.with_columns(
        lower=pl.Series(
            edges[
                np.clip(
                    np.searchsorted(edges, width["lower"].to_numpy(), side="right") - 1,
                    0,
                    len(edges) - 1,
                )
            ]
        ),
        upper=pl.Series(
            edges[
                np.minimum(
                    np.searchsorted(edges, width["upper"].to_numpy()), len(edges) - 1
                )
            ]
        ),
    )
    return snapped


def _total(h: pl.DataFrame, keys: list[str], weight: str, name: str) -> pl.DataFrame:
    """Return the summed weight per group as ``name``."""
    return (
        h.group_by(keys).agg(pl.col(weight).sum().alias(name))
        if keys
        else h.select(pl.col(weight).sum().alias(name))
    )


def core(
    k: float = 2.0,
    *,
    measure: str = "mean",
    smooth: float | None = None,
    above: float | None = None,
    floor: float | None = None,
    grid: tuple[float, ...] | None = None,
    label: str | None = None,
) -> Statistic:
    """Return a statistic of the core of the distribution: its bump, the mode plus and minus ``k`` standard deviations (``k`` is its control).

    The core is found on the smoothed density (``binstats.density``, ``binstats.half_width``):
    it reaches from the mode to where the density falls to ``exp(-k²/2)`` of its peak,
    the edges moved outward to the bin edges.

    Parameters
    ----------
    k : float
        Half-width of the core in standard deviations of a normal distribution.
    measure : {'mean', 'share', 'mode'}
        ``mean``: the mean of the bins in the core; ``share``: the share of the weight in
        it; ``mode``: the peak of the density.
    smooth : float, optional
        Standard deviation of the Gaussian smoothing of the density, in units of the
        axis. If None, four times the median width of the finite bins.
    above : float, optional
        The bump is found on the bins from this value on (e.g. raises only, so a spike
        at zero does not move it); the core's statistic covers every bin in it.
    floor : float, optional
        Lowest lower edge of the core. If None, it may reach below ``above``.
    grid : tuple of float, optional
        Points of the density. If None, the finite range in steps of the median bin
        width (at most 2000 points).
    label : str, optional
        Name of the statistic. If None, a name from ``measure``.
    """
    options: dict[str, Any] = {
        "smooth": smooth,
        "above": above,
        "floor": floor,
        "grid": grid,
    }

    def region(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _core_edges(
            h, by, context, float(context.param("k", k)), **options
        ).drop("mode")

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        axis, keys = context.axis, _keys(h, by)
        edges = _core_edges(h, by, context, float(context.param("k", k)), **options)
        if measure == "mode":
            return edges.select(*keys, value=pl.col("mode"))
        joined = (
            h.join(edges, on=keys, nulls_equal=True)
            if keys
            else h.join(edges, how="cross")
        )
        inside = joined.filter(
            (pl.col(f"{axis}_lo") >= pl.col("lower"))
            & (pl.col(f"{axis}_hi") <= pl.col("upper"))
        ).drop("mode", "lower", "upper")
        if measure == "mean":
            return _value(
                binstats.mean(inside, axis, by=by, **_options(context)), "mean"
            )
        # every group, a share of nothing in the core is zero, of nothing at all none
        shares = _total(h, keys, context.weight, "all")
        shares = (
            shares.join(
                _total(inside, keys, context.weight, "core"),
                on=keys,
                how="left",
                nulls_equal=True,
            )
            if keys
            else _join(shares, _total(inside, keys, context.weight, "core"), keys)
        )
        return shares.select(
            *keys,
            value=pl.when(pl.col("all") != 0).then(
                pl.col("core").fill_null(0) / pl.col("all")
            ),
        )

    words = {"mean": "Core mean", "share": "Share in the core", "mode": "Mode"}

    def name(context: Context) -> str:
        if label or measure == "mode":
            return label or words[measure]
        return f"{words[measure]} (mode ± {float(context.param('k', k)):g} sd)"

    # the mode does not depend on k: its region is the core at the given k
    control = Control(
        "k",
        "Core: standard deviations from the mode",
        "slider",
        k,
        min=0.5,
        max=4.0,
        step=0.25,
        marks={1.0: "1", 2.0: "2", 3.0: "3"},
    )
    statistic = Statistic(
        label or words[measure], func, format=PERCENT if measure == "share" else None, of_axis=measure != "share",
        controls=() if measure == "mode" else (control,), name=name, location=measure != "share", region=region,
    )  # fmt: skip
    return statistic


# ---------------------------------------------------------------------------
# Spread and shape
# ---------------------------------------------------------------------------


def std(variable: str, label: str = "Standard deviation") -> Statistic:
    """Return the standard deviation of a variable from its stored sums of values and squares (``binstats.std``)."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _value(binstats.std(h, variable, by=by), "std")

    return Statistic(
        label,
        func,
        of_axis=True,
        needs=frozenset({f"sum_{variable}", f"sum_{variable}_sq"}),
        weighted=False,
    )


def mad(label: str = "Median absolute deviation") -> Statistic:
    """Return the median absolute deviation from the median (``binstats.mad``); its region: the median plus and minus it."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _value(binstats.mad(h, context.axis, by=by, **_options(context)), "mad")

    def region(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        median = binstats.quantile(h, context.axis, 0.5, by=by, **_options(context))
        return _around(median, func(h, by, context), _keys(h, by), 1.0)

    return Statistic(label, func, of_axis=True, region=region)


def spread(
    upper: float = 0.9, lower: float = 0.1, label: str | None = None
) -> Statistic:
    """Return the distance between two quantiles, e.g. 90th less 10th percentile; the two are its control."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        table = _quantiles(h, by, context, *_pair(context, "q", (lower, upper)))
        return table.select(*_keys(h, by), value=pl.col("upper") - pl.col("lower"))

    def region(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _quantiles(h, by, context, *_pair(context, "q", (lower, upper)))

    def name(context: Context) -> str:
        low, high = _pair(context, "q", (lower, upper))
        return label or f"Spread: {high:.0%} less {low:.0%} quantile"

    control = Control(
        "q",
        "Between the quantiles",
        "range",
        (lower, upper),
        min=0.01,
        max=0.99,
        step=0.01,
        marks=QUANTILE_MARKS,
    )
    return Statistic(
        label or "Spread between quantiles",
        func,
        controls=(control,),
        name=name,
        region=region,
    )


def quantile_ratio(
    upper: float = 0.9, lower: float = 0.1, label: str | None = None
) -> Statistic:
    """Return the ratio of two quantiles, e.g. P90/P10, of a positive axis (``binstats.quantile_ratios``); the two are its control."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        table = _quantiles(h, by, context, *_pair(context, "q", (lower, upper)))
        return table.select(*_keys(h, by), value=pl.col("upper") / pl.col("lower"))

    def region(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _quantiles(h, by, context, *_pair(context, "q", (lower, upper)))

    def name(context: Context) -> str:
        low, high = _pair(context, "q", (lower, upper))
        return label or f"Ratio of the {high:.0%} to the {low:.0%} quantile"

    control = Control(
        "q",
        "Between the quantiles",
        "range",
        (lower, upper),
        min=0.01,
        max=0.99,
        step=0.01,
        marks=QUANTILE_MARKS,
    )
    return Statistic(
        label or "Ratio of quantiles",
        func,
        format=".2f",
        controls=(control,),
        name=name,
        region=region,
    )


def l_skewness(label: str = "L-skewness") -> Statistic:
    """Return the L-skewness, the third L-moment ratio (``binstats.lmoments``)."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _value(
            binstats.lmoments(h, context.axis, by=by, **_options(context)).select(
                *_keys(h, by), "t3"
            ),
            "t3",
        )

    return Statistic(label, func, format=".3f")


def skewness(measure: str = "kelley", label: str | None = None) -> Statistic:
    """Return a quantile-based skewness or shape measure (``binstats.quantile_shape``: ``"kelley"``, ``"bowley"``, ``"moors"``, ``"iqr"``, …)."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        quantiles = binstats.quantile(
            h,
            context.axis,
            list(binstats.QUANTILE_SHAPE_LEVELS),
            by=by,
            **_options(context),
        )
        return _value(
            binstats.quantile_shape(quantiles).select(*_keys(h, by), measure), measure
        )

    return Statistic(label or f"{measure.capitalize()} skewness", func, format=".3f")


def gini(label: str = "Gini coefficient") -> Statistic:
    """Return the Gini coefficient of a positive axis, its lower bound from the bins (``binstats.gini``)."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _value(
            binstats.gini(h, context.axis, by=by, tail=context.tail).drop("gini_upper"),
            "gini_lower",
        )

    # binstats.gini weighs by the count
    return Statistic(label, func, format=".3f", weighted=False)


def theil(variable: str, label: str = "Theil index") -> Statistic:
    """Return the Theil index of a variable from its stored sums (``binstats.theil``)."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _value(binstats.theil(h, variable, by=by), "theil")

    return Statistic(
        label,
        func,
        format=".3f",
        needs=frozenset(
            {f"sum_{variable}", f"sum_{variable}_log", f"sum_{variable}_xlog"}
        ),
        weighted=False,
    )


# ---------------------------------------------------------------------------
# Shares, ratios, totals
# ---------------------------------------------------------------------------


def share(
    label: str, lower: float = -float("inf"), upper: float = float("inf")
) -> Statistic:
    """Return the share of the weight with the axis in ``[lower, upper)`` (``binstats.share_between``)."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _value(
            binstats.share_between(
                h, context.axis, lower, upper, by=by, **_options(context)
            ),
            "share_between",
        )

    def region(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _constant(h, by, lower, upper)

    def split(
        h: pl.DataFrame, by: list[str], group: str, context: Context
    ) -> pl.DataFrame:
        # each group's weight in the range, over the weight of all groups
        keys, groups = _keys(h, by), _keys(h, [group])
        shares = binstats.share_between(
            h, context.axis, lower, upper, by=[*by, group], **_options(context)
        )
        weights = h.group_by([*keys, *groups]).agg(
            pl.col(context.weight).sum().alias("weight_of_group")
        )
        within = shares.with_columns(
            *[pl.col(c).cast(h.schema[c]) for c in [*keys, *groups]]
        ).join(weights, on=[*keys, *groups], nulls_equal=True)
        return _share_parts(within, keys, groups)

    return Statistic(label, func, format=PERCENT, region=region, split=split)


def _share_parts(
    within: pl.DataFrame, keys: list[str], groups: list[str]
) -> pl.DataFrame:
    """Return each group's part of a share of the weight: its weight in the range over the weight of all groups."""
    found = within.with_columns(
        part=pl.col("share_between") * pl.col("weight_of_group")
    )
    totals = (
        found.group_by(keys).agg(all=pl.col("weight_of_group").sum())
        if keys
        else found.select(all=pl.col("weight_of_group").sum())
    )
    joined = (
        found.join(totals, on=keys, nulls_equal=True)
        if keys
        else found.join(totals, how="cross")
    )
    return joined.select(
        *keys,
        *groups,
        contribution=pl.when(pl.col("all") != 0).then(pl.col("part") / pl.col("all")),
    )


def share_above(at: float, label: str | None = None) -> Statistic:
    """Return the share of the weight with the axis above ``at`` (``binstats.share_above``)."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        table = binstats.share_above(h, context.axis, at, by=by, **_options(context))
        return _value(table.drop(context.axis), "share_above")

    def region(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        return _constant(h, by, at, float("inf"))

    return Statistic(
        label or f"Share above {at:g}", func, format=PERCENT, region=region
    )


def ratio(
    label: str,
    numerator: str,
    denominator: str,
    *,
    less_one: bool = True,
    format: str = PERCENT,
) -> Statistic:
    """Return the ratio of two sum measures, less one if ``less_one`` (a growth rate); a zero denominator gives no value."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        denominator_sum = pl.col(denominator).sum()
        value = pl.col(numerator).sum() / denominator_sum - (1 if less_one else 0)
        columns = _keys(h, by)
        return h.group_by(columns).agg(value=pl.when(denominator_sum != 0).then(value))

    def split(
        h: pl.DataFrame, by: list[str], group: str, context: Context
    ) -> pl.DataFrame:
        # a growth rate's parts: each group's change over the total at the start
        part = pl.col(numerator).sum() - (pl.col(denominator).sum() if less_one else 0)
        return _parts(h, by, group, part, pl.col(denominator).sum())

    return Statistic(
        label,
        func,
        format=format,
        needs=frozenset({numerator, denominator}),
        weighted=False,
        split=split,
    )


def total(label: str | None = None) -> Statistic:
    """Return the summed weight (``binstats.total``), e.g. the number of units per group."""

    def func(h: pl.DataFrame, by: list[str], context: Context) -> pl.DataFrame:
        columns = _keys(h, by)
        return h.group_by(columns).agg(value=pl.col(context.weight).sum())

    def split(
        h: pl.DataFrame, by: list[str], group: str, context: Context
    ) -> pl.DataFrame:
        return _parts(h, by, group, pl.col(context.weight).sum(), None)

    return Statistic(label or "Total weight", func, format=",.0f", split=split)


def standard() -> dict[str, Statistic]:
    """Return the statistics every distribution page offers: quantiles (and the slider's), centres, spread, shape, the total weight."""
    standard_set = {
        "median": quantile(0.5),
        "q10": quantile(0.1, "10th percentile"),
        "q25": quantile(0.25, "25th percentile"),
        "q75": quantile(0.75, "75th percentile"),
        "q90": quantile(0.9, "90th percentile"),
        "quantile": quantile_at(),
        "mean": binned_mean(),
        "trimmed": trimmed_mean(0.1),
        "fenced": fenced_mean(1.5),
        "between": mean_between(),
        "huber": huber(),
        "core": core(2.0),
        "core_share": core(2.0, measure="share"),
        "mode": core(2.0, measure="mode"),
        "spread": spread(0.9, 0.1),
        "mad": mad(),
        "skewness": skewness("kelley"),
        "total": total(),
    }
    return standard_set


def merged(extra: Mapping[str, Statistic | None] | None) -> dict[str, Statistic]:
    """Return the standard statistics with ``extra`` added or replacing those of the same key; ``None`` drops one."""
    found = standard()
    for key, statistic in (extra or {}).items():
        if statistic is None:
            found.pop(key, None)
        else:
            found[key] = statistic
    return found


def offered(page: Page) -> dict[str, Statistic]:
    """Return every statistic a distribution page offers, by key, in menu order: the standard ones (unless ``standard`` is False), the page's own, a share per band."""
    if not isinstance(page.content, Distribution):
        return {}
    content: Distribution = page.content
    bands = {
        key: share(band.label, band.lower, band.upper)
        for key, band in content.bands.items()
    }
    found = {**(standard() if content.standard else {}), **content.statistics, **bands}
    return found


def resolved(page: Page, extra: Mapping[str, Statistic | None] | None) -> Page:
    """Return a page with the statistics of a ``build`` registry: the standard ones with ``extra`` (``merged``), then the page's own."""
    if not isinstance(page.content, Distribution) or not extra:
        return page
    content: Distribution = page.content
    base = merged(extra) if content.standard else {}
    return replace(
        page,
        content=replace(
            content, statistics={**base, **content.statistics}, standard=False
        ),
    )
