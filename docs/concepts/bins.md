# Open bins and spread

A histogram does not say where in its bin a value lies. A statistic must assume it. Two
options, the same on every function, say how.

## Spread: within a bin

| `spread` | Assumption | Needs |
|---|---|---|
| `"uniform"` | The weight lies evenly in the bin | |
| `"mean_split"` | The bin is split at its mean into two even parts, so that the bin keeps its mean | `count`, `sum_<axis>` |

With narrow bins the two give nearly the same. In wide bins and in the tails,
`"mean_split"` is usually closer to the records.

Whatever the spread, a result at a bin's edge is exact. Within a bin it is interpolated.

## Tail: open outer bins

An outer bin from 50 to infinity has no width, so nothing can be spread in it. Without
further information, a quantile that falls into it is unknown, and binstats returns a
missing value. `tail` closes the bin:

| `tail` | The open bin | Needs |
|---|---|---|
| `None` | Stays open: what depends on it is missing | |
| `"edge"` | Its weight lies on its finite edge | |
| `"minmax"` | Ends at the smallest or largest value | `min_<axis>`, `max_<axis>` |
| `"pareto"` | An open top bin follows a Pareto distribution with the bin's mean (`quantile` only) | `count`, `sum_<axis>` |

`"edge"` is a floor, not an estimate: a 99% quantile at the edge says "50 or more". The
fan chart caps its bands in this way and warns. The viewer uses `"edge"` unless the page
says otherwise.

The best answer to an open bin is a histogram whose outer edges lie far enough out.

## Exact or from the bins?

| Question | From the stored sums, exact | From the bins |
|---|---|---|
| Mean | `average` | `mean` |
| Variance, standard deviation | `var`, `std` | |
| Theil index | `theil` | |
| Gini coefficient | | `gini`: a lower and an upper bound |
| Quantiles, shares, distances | | `quantile`, `share_above`, `distance` |

Use `mean` where you need its options, for example a mean within the fences of a boxplot.
