# Changelog

All notable changes to binstats are documented here. The format is
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.2] - 2026-12-29

### Added

- Documentation: home, get started, concepts, how-to examples, a guide to the viewer with a picture of every view, and a reference of `binstats`, `binstats.charts` and `binstats.viz`.
- `binstats.charts.plotly_fan`, `plotly_shares`, `plotly_heatmap` and `plotly_ridge`: the charts with plotly, from the same data and tables as `plot_<kind>`, with the extra `plotly`. The viewer draws with them.
- `prep_fan_plot` takes `spread` and `tail`; the viewer's fan uses those of its page.
- A missing extra is named: `plotly not installed: pip install "binstats[plotly]"`.
- A renderer of saved figures receives the number format of the distribution's axis as `axisformat`.

### Changed

- The reference of `ref="others"` is named `others` in every comparison; `polarization`, `distance` and `decompose_quantile` wrote `others <level>`.
- An offset in months or years compares by month where each month has one date, so month ends find their reference.
- `share_between` raises if `lower` is not below `upper`, `lorenz` and `half_width` if a level is outside its range.
- The viewer offers "Shares in the bins around zero" only for an axis with values on both sides of zero.
- A renderer that passes all its settings on to a plot function must read or drop the new key `axisformat`.
- The demo, the examples and the documentation use train delays, bike rides, power output and temperatures.

### Fixed

- `polarization` is right where the bins are wide or differ between the sides, and where the level reaches beyond the reference.
- A histogram given by keyword (`h=`) with 32-bit counts no longer overflows.
- `normalize`, `theil` and `mode` return a missing value for a group without weight; a NaN there spread to other groups on Polars.
- `cdf` and `share_above` keep a group without a name when each group has its own point; `decompose_quantile` gives it its parts.
- `decompose_quantile_shapley` names the quantile level (`q`) of each row when given several.
- `filter` finds dates given as text in a list, and takes arrays; on Polars also in a slice.
- `pair` with `ref="pooled"` works without `keys`.
- `mad`, `lmoments`, `huber` and `trimmed_mean` accept an empty histogram, `export` a group without a name.
- The viewer's "Contributions by group" counts a group that is gone since the reference period.
- The viewer compares weekly data by day; a period could match several.
- The viewer draws with number formats that Python does not know, such as `~s`.
- The extra `viz` installs `pyarrow`: without it, `binstats.viz` failed on a pandas histogram with text columns under pandas 3.
- The viewer's boxplot draws the boxes of several groups side by side; they lay on top of each other.
- A viewer `Grid` with whole-number edges works; a selection on it failed with a Polars error.
- The viewer's "Ridges over time" works when the drawn range ends at an open outer bin, as it does by default; it failed. The density of a period no longer rises at that end.
- The viewer's share charts name their bins in the axis's own unit; they printed percent on every axis (4 minutes as "400%").
- The viewer's fan has no stray markers when it shows fewer than 20 periods.
- The demo's saved fan, shares, heatmap and ridge figures show the axis's own unit; they were drawn in percent on every axis.

## [0.0.1] - 2026-12-08

First release.

### Added

- `binstats`: statistics, comparisons and decompositions on binned distributions (pandas, Polars, PySpark). pandas 2.2 and pandas 3 are supported.
- `binstats.charts`: static charts of a histogram (`plot_<kind>`) and their tables (`<kind>_table`), with the extra `charts`.
- `binstats.viz`: a Dash viewer of binstats histograms, with the extra `viz` and a demo (`examples/viz_demo`).
- `binstats.reweight` takes an external target table as `ref` (post-stratification): one axis, joint cells, or margins fitted by raking; options `observed`, `strict`, `tol`, `max_iter`; `along` is optional with a target table.
