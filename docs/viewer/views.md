# All views

The viewer has 45 views in six places on the page. A page offers a view as soon as its
description and its histogram have what the view needs; you do not switch views on.
"Needs" below lists this. [Describe a page](describe.md) explains the settings it names.

A place with several views has a menu in the sidebar. `Page.views` sets the view shown
first, by the key given with each view: `views={"chart": "fan", "map": "tiles"}`.

"The statistic" is the one chosen in the sidebar. "The period" and "the reference
period" are the two controls of the same name. The pictures use synthetic data
(`examples/viz_demo`).

## Chart

The main chart: mostly developments over time. Its key in `Page.views` is `chart`.

### Lines over time

`lines` · Needs a distribution page with a time axis.

The statistic over time, one line per group. With several series, every series is drawn.

![Lines over time](../images/views/chart-lines.webp)

### One chart per group

`panels` · Needs a distribution page with a time axis.

The same lines, with one small chart per group.

![One chart per group](../images/views/chart-panels.webp)

### Heatmap: time by group

`time_by_group` · Needs a distribution page with a time axis.

The statistic as colour: one row per group, one column per period. Good for many groups.

![Heatmap: time by group](../images/views/chart-time_by_group.webp)

### Fan: percentiles over time

`fan` · Needs a distribution page with a time axis.

The percentiles of the distribution over time as shaded bands, with the median. The control "Percentiles" chooses many bands, a narrow fan or the quartiles.

![Fan: percentiles over time](../images/views/chart-fan.webp)

### Heatmap: distribution over time

`time_by_bins` · Needs a distribution page with a time axis.

The whole distribution over time as colour: one column per period, one row per bin.

![Heatmap: distribution over time](../images/views/chart-time_by_bins.webp)

### Shares in the bins over time

`band_shares` · Needs a distribution page with a time axis, and `bands` or `share_edges`.

The share of the weight in each band over time, stacked to 100%.

![Shares in the bins over time](../images/views/chart-band_shares.webp)

### Shares in the bins around zero

`diverging` · Needs a distribution page with a time axis, `bands` or `share_edges`, and values on both sides of zero.

The same shares, stacked up and down from zero, so that falls and rises separate. "Shares of" sets the base: each period's total, or the total of the first period of the same year.

![Shares in the bins around zero](../images/views/chart-diverging.webp)

### Ridges over time

`ridges_over_time` · Needs a distribution page with a time axis.

The density of each year, quarter or month, one below the other. "Smoothing" evens out the curves.

![Ridges over time](../images/views/chart-ridges_over_time.webp)

### Groups: level and change

`scatter` · Needs a distribution page with a time axis.

One dot per group: its level in the period against its change since the reference period. The size is the weight.

![Groups: level and change](../images/views/chart-scatter.webp)

### Bars by group (in the period)

`group_bars` · Needs a distribution page.

The statistic per group in the period, as bars.

![Bars by group (in the period)](../images/views/chart-group_bars.webp)

### By percentile of the level

`by_percentile` · Needs a distribution page with a `level`.

The statistic along the percentiles of another variable, for example delay by percentile of the trip's distance.

![By percentile of the level](../images/views/chart-by_percentile.webp)

### Distance to the reference period

`distance` · Needs a distribution page with a time axis.

How far each period's distribution lies from the one in the reference period: the Kolmogorov-Smirnov distance and the total variation. 0 means equal.

![Distance to the reference period](../images/views/chart-distance.webp)

### Polarization against the reference period

`polarization` · Needs a distribution page with a time axis.

Whether the distribution moved towards its ends (above 0) or its middle (below 0) since the reference period: overall (`mrp`), in the lower half (`lrp`) and in the upper half (`urp`).

![Polarization against the reference period](../images/views/chart-polarization.webp)

### Decomposition: composition and within

`decomposition` · Needs a distribution page with a time axis, a grouping, and a statistic whose change can be split (a quantile, or a mean from a stored sum).

The change of the statistic since the reference period in two parts: the groups' shares changed (composition), or the groups themselves changed (within).

![Decomposition: composition and within](../images/views/chart-decomposition.webp)

### Decomposition (Shapley)

`shapley` · Needs the same as the decomposition.

The same split, averaged over both orders of the two parts, so that neither comes first.

![Decomposition (Shapley)](../images/views/chart-shapley.webp)

### Fixed composition

`fixed` · Needs a distribution page with a time axis, and a grouping.

The statistic as it is, and with the groups' shares held at the first period.

![Fixed composition](../images/views/chart-fixed.webp)

### Contributions by group

`contributions` · Needs a distribution page with a time axis, and a grouping.

Each group's contribution to the statistic's level or to its change. Controls choose which, and how many groups are drawn; the others are added up.

![Contributions by group](../images/views/chart-contributions.webp)

### Variance within and between groups

`variance` · Needs a distribution page with a time axis, a grouping, and the measures `sum_<axis>` and `sum_<axis>_sq`.

The change of the variance since the reference period, within and between the groups.

![Variance within and between groups](../images/views/chart-variance.webp)

### Theil index within and between groups

`inequality` · Needs a distribution page with a time axis, a grouping, and the measures `sum_<axis>`, `sum_<axis>_log` and `sum_<axis>_xlog`.

The Theil index, within and between the groups.

![Theil index within and between groups](../images/views/chart-inequality.webp)

### Growth of the weight by group

`weight_growth` · Needs a distribution page with a time axis, and a grouping.

The growth of the total weight since the reference period, by each group's contribution.

![Growth of the weight by group](../images/views/chart-weight_growth.webp)

### Parts

`parts` · Needs a contributions page with a time axis.

The parts of a total's change, stacked, with their total as a line.

![Parts](../images/views/chart-parts.webp)

### By group: each group's contribution

`groups` · Needs a contributions page with a time axis, and a grouping.

The same change by group: each group's parts added up.

![By group: each group's contribution](../images/views/chart-groups.webp)

### Parts within each group (own base)

`within` · Needs a contributions page with a time axis, and a grouping.

The parts inside each group, relative to the group's own total. One small chart per group.

![Parts within each group (own base)](../images/views/chart-within.webp)

### Mean per unit: composition and within

`shift` · Needs a contributions page with a time axis, a grouping, and `measures`.

The growth of the mean per unit: the groups' shares changed, or the groups themselves changed.

![Mean per unit: composition and within](../images/views/chart-shift.webp)

### Waterfall: one period part by part

`waterfall` · Needs a contributions page with a time axis.

The parts of one period as steps from zero to the total.

![Waterfall: one period part by part](../images/views/chart-waterfall.webp)

## Distribution

The distribution in the period. The chosen statistics are marked on it. Its key in `Page.views` is `distribution`.

### Shares per bin

`shares` · Needs a distribution page.

The share of the weight per bin, one line per group.

![Shares per bin](../images/views/distribution-shares.webp)

### Histogram: bins of a minimum weight

`histogram` · Needs a distribution page.

Bars whose area is the share. Neighbouring bins are merged until each holds a minimum share, which a control sets.

![Histogram: bins of a minimum weight](../images/views/distribution-histogram.webp)

### Cumulative distribution

`cdf` · Needs a distribution page.

The share of the weight below each value, one curve per group.

![Cumulative distribution](../images/views/distribution-cdf.webp)

### Density ridges

`ridges` · Needs a distribution page.

The density of each group, one below the other, with its mode marked.

![Density ridges](../images/views/distribution-ridges.webp)

### Boxplot by group

`boxplot` · Needs a distribution page.

A box per group: quartiles, median, mean and whiskers.

![Boxplot by group](../images/views/distribution-boxplot.webp)

### Joint: by another interval facet

`joint` · Needs a distribution page with an interval facet.

The distribution inside each bin of another interval facet, as colour.

![Joint: by another interval facet](../images/views/distribution-joint.webp)

### Change of each percentile

`quantile_curves` · Needs a distribution page with a time axis.

How much each percentile changed since the reference period (a growth incidence curve).

![Change of each percentile](../images/views/distribution-quantile_curves.webp)

### Against the reference period

`change` · Needs a distribution page with a time axis.

The distribution now and in the reference period, and the difference per bin below.

![Against the reference period](../images/views/distribution-change.webp)

### Lorenz curve

`lorenz` · Needs a distribution page whose axis has no negative values.

The share of the total held by the lowest share of the counts, whatever the page's weight. The diagonal is equality.

![Lorenz curve](../images/views/distribution-lorenz.webp)

## Map

The statistic by region. A click on a region filters the page to it; further clicks add or remove regions. Its key in `Page.views` is `map`.

### Colour

`colour` · Needs a distribution page with a `map`.

Each region coloured by the statistic.

![Colour](../images/views/map-colour.webp)

### Colour vs all regions

`diverging` · Needs a distribution page with a `map`.

Each region coloured by its gap to all regions together.

![Colour vs all regions](../images/views/map-diverging.webp)

### Circles: size = weight

`circles` · Needs a distribution page with a `map`.

A circle per region: the size is the weight, the colour the statistic.

![Circles: size = weight](../images/views/map-circles.webp)

### Bars: shares in the bands

`bars` · Needs a distribution page with a `map` and `bands`.

Small bars per region: the shares in the page's bands.

![Bars: shares in the bands](../images/views/map-bars.webp)

### Tile grid with time series

`tiles` · Needs a distribution page with a `map` and a time axis.

A grid of equal squares, each with the region's development over time.

![Tile grid with time series](../images/views/map-tiles.webp)

### Distance to all regions

`distance` · Needs a distribution page with a `map`.

How far each region's distribution lies from that of all regions (Kolmogorov-Smirnov).

![Distance to all regions](../images/views/map-distance.webp)

### Flows: arrows on the map

`arrows` · Needs a `map`, and `flows` that end on the map's regions.

The largest flows as arrows, over each region's net inflow.

![Flows: arrows on the map](../images/views/map-arrows.webp)

## Flows

The weight from one category to another, for example from the region of departure to that of arrival. Its key in `Page.views` is `flows`.

### Every pair (matrix)

`matrix` · Needs `flows`.

Every pair as a matrix: rows are origins, columns destinations. The diagonal stayed.

![Every pair (matrix)](../images/views/flows-matrix.webp)

### Origins to destinations (Sankey)

`sankey` · Needs `flows`.

The largest flows as bands from origins to destinations. A control sets how many.

![Origins to destinations (Sankey)](../images/views/flows-sankey.webp)

## Weights

How much data is behind each point. Its key in `Page.views` is `weights`.

### Weight per point

`weights` · Needs nothing.

The weight per period and group. Look here before you trust a small group.

![Weight per point](../images/views/weights-weights.webp)

## Data

What the page is drawn from. Its key in `Page.views` is `data`.

### The histogram

`describe` · Needs nothing.

The axes and measures of the histogram with their first and last values. A note names bin edges that cut a stored bin.

![The histogram](../images/views/data-describe.webp)
