"""Charts that binstats computes and another library draws."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from .. import _chart_numbers
from ._common import numbers_of, split_options


def drawn_with(
    kind: Literal["fan", "shares", "heatmap", "ridge"], draw: Callable[..., Any]
) -> Callable[..., Any]:
    """Return a chart of a histogram that `draw` draws, e.g. in a house style.

    The chart takes the histogram, the axis and the options of the statistic as
    :func:`plot_fan` and the others do. It passes the numbers and every other option on
    to `draw`.

    Parameters
    ----------
    kind : {'fan', 'shares', 'heatmap', 'ridge'}
        The chart whose numbers are computed.
    draw : callable
        Function ``(numbers, **options)`` that draws the chart, with `numbers` a mapping
        as for ``plot_<kind>``. Its result is returned.

    Examples
    --------
    >>> def count(numbers, *, title):
    ...     return f"{title}: {len(numbers)} days"
    >>> plot = charts.drawn_with("fan", count)
    >>> plot(h, "delay", quantiles="deciles", title="Delays")
    """
    compute = getattr(_chart_numbers, kind)
    defining = {"fan": (), "ridge": ("grid",)}.get(kind, ("edges",))

    def plot(data: Any, axis: str | None = None, *args: Any, **options: Any) -> Any:
        if len(args) > len(defining):
            msg = f"too many positional arguments: {args[len(defining) :]}"
            raise TypeError(msg)
        options |= dict(zip(defining, args, strict=False))
        statistic, others = split_options(options, compute)
        return draw(numbers_of(data, axis, compute, **statistic), **others)

    return plot
