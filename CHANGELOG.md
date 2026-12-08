# Changelog

All notable changes to binstats are documented here. The format is
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `binstats`: statistics, comparisons and decompositions on binned distributions (pandas, Polars, PySpark).
- `binstats.viz`: a Dash viewer of binstats histograms, with a demo (`examples/viz_demo`).
- `binstats.reweight` takes an external target table as `ref` (post-stratification): one axis, joint cells, or margins fitted by raking; options `observed`, `strict`, `tol`, `max_iter`; `along` is optional with a target table.

### Changed

- pandas 3 is supported next to pandas 2.2; the `pandas<3` pin is removed.
- The viewer is the subpackage `binstats.viz`; the top-level package `binstats_viz` is gone.
- `prep_fan_plot`, `prep_ridge_plot`, `prep_shares_plot` and `prep_heatmap_plot` annotate `h` as a frame of any engine, as they already accepted.

### Fixed

- `quantile_shape`, `quantile_ratios` and `share_between` return column labels of pandas' own type on pandas 3 (they were `object`).
