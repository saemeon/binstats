# Comparing with a reference

Every comparison and every decomposition takes the same two arguments:

- `along`: the axis whose levels are compared, for example `"date"`;
- `ref`: the **reference** of each level.

| `ref` | Each level is compared with |
|---|---|
| `"red"` or `pd.Timestamp("2024-01-01")` | This one level |
| `pd.DateOffset(years=1)` | The level this much earlier |
| `binstats.first_of_year(h["date"])` | The first period of its year |
| A function of the level | What the function returns |
| `"pooled"` | All levels together |
| `"others"` | All other levels together |

The result has the level in `date` and its reference in `date_ref`. A level whose
reference is not in the data is left out. Offsets in months go by month where each month
has one date, so month ends match too.

`by` compares within each group: `by="line"` compares each line with itself a year before.

## Compare

| Function | Says |
|---|---|
| `distance` | How far the distributions are apart, for example in minutes |
| `divergence` | How different the shares of the bins are |
| `polarization` | Whether weight moved to the tails or to the middle |
| `quantile_curves` | The change of each quantile |
| `pair` | The two sides next to each other, cell by cell: the input for a comparison of your own |

## Decompose

A decomposition splits the difference of a statistic into parts that add up to it:

- **composition**: the mix of the groups changed, for example more long journeys;
- **structure**: the groups themselves changed, for example long journeys are later.

| Function | Splits |
|---|---|
| `decompose_growth` | The growth of a total |
| `decompose_mean`, `decompose_quantile`, `decompose_variance` | A mean, a quantile, a variance |
| `decompose_mean_shapley`, `decompose_quantile_shapley` | The same over several groupings at once |
| `decompose_inequality` | A level of inequality, within and between groups |

A group that is there on one side only counts as entry or exit, so it belongs to the
composition. Only the sum of the composition over the groups has a meaning of its own.
The viewer calls the structure "within".

## Hold the mix fixed

`reweight` gives the groups the shares they have in the reference, or in a table of
yours, such as a census. Any statistic of the result is then at a fixed composition.
