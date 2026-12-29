# Changelog

All notable changes to binstats are documented here. The format is
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- The extra `viz` installs `pyarrow`: without it, `binstats.viz` failed on a pandas histogram with text columns under pandas 3.

## [0.0.1] - 2026-12-08

First release.

### Added

- `binstats`: statistics, comparisons and decompositions on binned distributions (pandas, Polars, PySpark). pandas 2.2 and pandas 3 are supported.
- `binstats.charts`: static charts of a histogram (`plot_<kind>`) and their tables (`<kind>_table`), with the extra `charts`.
- `binstats.viz`: a Dash viewer of binstats histograms, with the extra `viz` and a demo (`examples/viz_demo`).
- `binstats.reweight` takes an external target table as `ref` (post-stratification): one axis, joint cells, or margins fitted by raking; options `observed`, `strict`, `tol`, `max_iter`; `along` is optional with a target table.
