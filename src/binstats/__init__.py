"""Statistics on histograms: binned measures over named axes, one row per cell.

Functions take a pandas, Polars or PySpark frame; overview in
``docs/histogram.md``.
"""

from importlib import metadata as _metadata

try:
    __version__ = _metadata.version("binstats")
except _metadata.PackageNotFoundError:
    __version__ = "unknown"

from ._axes import (
    axes,
    edges,
    first_of_year,
    is_coarsening,
    labels,
    measures,
    quantile_edges,
)
from .build import bin, histogram  # noqa: A004
from .comparison import distance, divergence, pair, polarization
from .decomposition import (
    decompose_growth,
    decompose_inequality,
    decompose_mean,
    decompose_mean_shapley,
    decompose_quantile,
    decompose_quantile_shapley,
    decompose_variance,
)
from .export import export
from .indices import (
    QUANTILE_SHAPE_LEVELS,
    SHARE_RATIO_LEVELS,
    fixed_composition_quantile,
    lorenz,
    quantile_curves,
    quantile_ratios,
    quantile_shape,
    share_above,
    share_between,
    share_ratios,
)
from .ops import (
    concat,
    filter,  # noqa: A004
    min_weight_edges,
    normalize,
    project,
    rebin,
    remove,
    reweight,
    with_labels,
)
from .plot import (
    prep_fan_plot,
    prep_heatmap_plot,
    prep_ridge_plot,
    prep_shares_plot,
)
from .representations import bins, cdf, density, mass, quantile, unresolved
from .schema import Axis, Schema, check, describe, schema
from .stats import (
    average,
    boxplot,
    gini,
    half_width,
    huber,
    lmoments,
    mad,
    mean,
    mode,
    per_group,
    std,
    theil,
    total,
    trimmed_mean,
    var,
    whiskers,
)

__all__ = [
    "prep_fan_plot",
    "prep_heatmap_plot",
    "prep_ridge_plot",
    "prep_shares_plot",
    "QUANTILE_SHAPE_LEVELS",
    "SHARE_RATIO_LEVELS",
    "Axis",
    "Schema",
    "average",
    "axes",
    "edges",
    "is_coarsening",
    "labels",
    "bin",
    "bins",
    "boxplot",
    "cdf",
    "check",
    "concat",
    "decompose_growth",
    "decompose_inequality",
    "decompose_mean",
    "decompose_mean_shapley",
    "decompose_quantile",
    "decompose_quantile_shapley",
    "decompose_variance",
    "density",
    "describe",
    "distance",
    "export",
    "divergence",
    "filter",
    "first_of_year",
    "fixed_composition_quantile",
    "gini",
    "half_width",
    "histogram",
    "huber",
    "lmoments",
    "lorenz",
    "mad",
    "mass",
    "mean",
    "measures",
    "min_weight_edges",
    "mode",
    "normalize",
    "pair",
    "per_group",
    "polarization",
    "project",
    "quantile",
    "quantile_curves",
    "quantile_edges",
    "quantile_ratios",
    "quantile_shape",
    "rebin",
    "remove",
    "reweight",
    "schema",
    "share_above",
    "share_between",
    "share_ratios",
    "std",
    "theil",
    "total",
    "trimmed_mean",
    "unresolved",
    "var",
    "whiskers",
    "with_labels",
]
