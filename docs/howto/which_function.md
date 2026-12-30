# Which function?

| Question | Function |
|---|---|
| **Build and shape** | |
| Make a histogram from records | `histogram` |
| Use a table that is binned already | Name its columns [as binstats expects](../concepts/histogram.md), then `check` |
| Drop an axis | `project` |
| Merge bins, or months into quarters | `rebin` |
| Merge bins until each has enough weight | `min_weight_edges`, then `rebin` |
| Keep or remove some groups | `filter`, `remove` |
| Put two histograms together | `concat` |
| **Describe** | |
| What does a typical value look like? | `quantile` (median), `average` (exact mean) |
| The same, without the influence of outliers | `trimmed_mean`, `huber`, `mode` |
| How wide is the distribution? | `std`, `mad`, `quantile` at two levels |
| Is it skewed, does it have heavy tails? | `quantile_shape`, `lmoments` |
| How many are above a value, or in a range? | `share_above`, `share_between` |
| How unequal are positive values? | `gini`, `theil`, `lorenz`, `share_ratios` |
| **Compare** | |
| How far did the distribution move? | `distance` |
| Which part of the distribution moved? | `quantile_curves` |
| Did the middle get thinner? | `polarization` |
| **Explain** | |
| Why did the mean or the median change? | `decompose_mean`, `decompose_quantile` |
| Which groups make a total grow? | `decompose_growth` |
| What if the mix of the groups had not changed? | `reweight`, then the statistic |
| **Draw** | |
| A distribution over time | [`binstats.charts`](../reference/charts.md): `charts.plot_fan`, `charts.plot_shares`, `charts.plot_heatmap`, `charts.plot_ridge` |
| Draw a result with another tool | `to_arrays` |
| Explore it in the browser | [`binstats.viz`](../start/viewer.md) |
| **Your own** | |
| A statistic that is not built in | `bins`, `per_group` |
| A comparison that is not built in | `pair` |

[The reference](../reference/binstats.md) describes each function.
