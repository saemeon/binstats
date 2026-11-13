## binstats: statistics and charts of a histogram

A histogram holds counts (and sums) per cell of its axes. binstats computes statistics
from it on any engine (pandas, Polars, Spark), and `binstats.prep_<kind>_plot`
returns the table of a `binstats.charts` chart from it.
