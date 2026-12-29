# Changelog

All notable changes to binstats are documented here. The format is
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.2] - 2026-12-29

### Added

- Documentation: a home page, a guide to the viewer with every setting, a picture of every view, a reference of the functions.
- `binstats.charts.plotly_fan`, `plotly_shares`, `plotly_heatmap` and `plotly_ridge`: the charts with plotly, from the same data and tables as `plot_<kind>`, with the extra `plotly`. The viewer draws with them.
- A renderer of saved figures receives the number format of the distribution's axis as `axisformat`.

### Changed

- A renderer that passes all its settings on to a plot function must read or drop the new key `axisformat`.
- The demo, the examples and the documentation use train delays, bike rides, power output and temperatures.

### Fixed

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
