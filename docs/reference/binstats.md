# binstats

Every public function, by task. [Which function?](../howto/which_function.md) starts from
a question; [the histogram](../concepts/histogram.md) explains the table they work on.

Most functions also take the keyword `sort`, which the signatures below do not show.
Statistics sort their result by default. Functions that return a histogram do not.

## Build

Make a histogram, or its bins.

::: binstats.histogram

::: binstats.bin

::: binstats.quantile_edges

::: binstats.min_weight_edges

## Read

What a histogram holds.

::: binstats.schema.schema

::: binstats.describe

::: binstats.check

::: binstats.axes

::: binstats.measures

::: binstats.edges

::: binstats.labels

::: binstats.with_labels

::: binstats.is_coarsening

::: binstats.Axis

::: binstats.Schema

## Select and reshape

Each function returns a histogram.

::: binstats.filter

::: binstats.remove

::: binstats.project

::: binstats.rebin

::: binstats.concat

::: binstats.normalize

::: binstats.reweight

## Location and spread

One value or a few per group.

::: binstats.quantile

::: binstats.mean

::: binstats.average

::: binstats.trimmed_mean

::: binstats.huber

::: binstats.mode

::: binstats.std

::: binstats.var

::: binstats.mad

::: binstats.half_width

::: binstats.whiskers

::: binstats.boxplot

::: binstats.lmoments

::: binstats.quantile_shape

::: binstats.total

::: binstats.per_group

## Shares and inequality

::: binstats.share_between

::: binstats.share_above

::: binstats.share_ratios

::: binstats.quantile_ratios

::: binstats.gini

::: binstats.lorenz

::: binstats.theil

## The distribution

The distribution as a table.

::: binstats.bins

::: binstats.mass

::: binstats.density

::: binstats.cdf

::: binstats.unresolved

## Compare

A level against a reference: another period, another group or all groups.

::: binstats.pair

::: binstats.distance

::: binstats.divergence

::: binstats.polarization

::: binstats.quantile_curves

::: binstats.fixed_composition_quantile

::: binstats.first_of_year

## Decompose

A change split into parts.

::: binstats.decompose_growth

::: binstats.decompose_mean

::: binstats.decompose_mean_shapley

::: binstats.decompose_quantile

::: binstats.decompose_quantile_shapley

::: binstats.decompose_variance

::: binstats.decompose_inequality

## Chart tables and export

The tables that `binstats.charts` and the viewer draw.

::: binstats.prep_fan_plot

::: binstats.prep_heatmap_plot

::: binstats.prep_ridge_plot

::: binstats.prep_shares_plot

::: binstats.export.export

## Constants

::: binstats.QUANTILE_SHAPE_LEVELS

::: binstats.SHARE_RATIO_LEVELS
