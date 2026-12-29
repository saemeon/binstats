# binstats

Every public function, by task. [The histogram](../histogram.md) explains the table they
work on.

Most functions also take the keyword `sort`, which the signatures below do not show.
Statistics sort their result by default. Functions that return a histogram do not.

## Build

Make a histogram, or its bins.

::: binstats
    options:
      show_root_heading: false
      show_docstring_description: false
      members:
        - histogram
        - bin
        - quantile_edges
        - min_weight_edges

## Read

What a histogram holds.

::: binstats.schema.schema
    options:
      show_root_heading: true
      show_root_toc_entry: true
      show_root_full_path: false

::: binstats
    options:
      show_root_heading: false
      show_docstring_description: false
      members:
        - describe
        - check
        - axes
        - measures
        - edges
        - labels
        - with_labels
        - is_coarsening
        - Axis
        - Schema

## Select and reshape

Each function returns a histogram.

::: binstats
    options:
      show_root_heading: false
      show_docstring_description: false
      members:
        - filter
        - remove
        - project
        - rebin
        - concat
        - normalize
        - reweight

## Location and spread

One value or a few per group.

::: binstats
    options:
      show_root_heading: false
      show_docstring_description: false
      members:
        - quantile
        - mean
        - average
        - trimmed_mean
        - huber
        - mode
        - std
        - var
        - mad
        - half_width
        - whiskers
        - boxplot
        - lmoments
        - quantile_shape
        - total
        - per_group

## Shares and inequality

::: binstats
    options:
      show_root_heading: false
      show_docstring_description: false
      members:
        - share_between
        - share_above
        - share_ratios
        - quantile_ratios
        - gini
        - lorenz
        - theil

## The distribution

The distribution as a table.

::: binstats
    options:
      show_root_heading: false
      show_docstring_description: false
      members:
        - bins
        - mass
        - density
        - cdf
        - unresolved

## Compare

A level against a reference: another period, another group or all groups.

::: binstats
    options:
      show_root_heading: false
      show_docstring_description: false
      members:
        - pair
        - distance
        - divergence
        - polarization
        - quantile_curves
        - fixed_composition_quantile
        - first_of_year

## Decompose

A change split into parts.

::: binstats
    options:
      show_root_heading: false
      show_docstring_description: false
      members:
        - decompose_growth
        - decompose_mean
        - decompose_mean_shapley
        - decompose_quantile
        - decompose_quantile_shapley
        - decompose_variance
        - decompose_inequality

## Chart tables and export

The tables that `binstats.charts` and the viewer draw.

::: binstats
    options:
      show_root_heading: false
      show_docstring_description: false
      members:
        - prep_fan_plot
        - prep_heatmap_plot
        - prep_ridge_plot
        - prep_shares_plot

::: binstats.export.export
    options:
      show_root_heading: true
      show_root_toc_entry: true
      show_root_full_path: false

## Constants

::: binstats
    options:
      show_root_heading: false
      show_docstring_description: false
      members:
        - QUANTILE_SHAPE_LEVELS
        - SHARE_RATIO_LEVELS
