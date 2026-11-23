# Roadmap
Statistics on binned distributions on any engine, and their Dash viewer.

## In progress
## Todo
## Review
## Ideas
- Uncertainty of binned statistics (`docs/histogram.md` §9, not built yet)

## Topics

#### pandas 3
done when: the test suite passes on pandas 3 and the `pandas<3` pin is removed
- 21 tests fail on pandas 3 (row order and dtypes).

#### Reweighting to external targets
done when: the design questions below are decided and logged in `devdocs/log.md`, so the function can be built
Idea (owner, via the corp-labour session, 2026-11-23): upweight subgroups that the data under-represent. This is post-stratification: weight each cell of one axis by target share / observed share (for example wage bands against the FSO earnings survey, company size against STATENT). Every count and sum in the cell is multiplied by the weight, as in `binstats.reweight`, but the reference is an external target, not a level in the data. `reweight` already covers the internal reference versions (base year, average over all years, chain-linked). Several targets at once is raking (iterative proportional fitting). Consumer: corp-labour ROADMAP item "Coverage and reweighting".
Conditions: the axis means the same in the data and in the target (net against gross for wage bands; for growth, an axis fixed before the outcome); it fixes representation only along that axis (missing at random within cells); the weights stay fixed or move slowly, else the reweighting moves the growth rate.
- Q: One function with an external `ref` (a target table), or a separate `reweight_to(h, group, target_shares)`?
  - why: decides the public API; `reweight` today takes `ref="pooled"`, a level of `along`, or a DateOffset
  - options: external ref in reweight | separate reweight_to
  - proposed: separate reweight_to, so `reweight` keeps one meaning (a reference inside the data)
- Q: Targets per level of `along` (time-varying margins), or fixed targets?
  - why: time-varying margins follow the population, but moving weights move growth rates
  - options: fixed only | per along level | both
  - proposed: both, with fixed as the default
- Q: Several axes at once (raking): in scope, and with which convergence and empty-cell rules?
  - why: raking needs a tolerance, an iteration limit and a rule for cells with no observations
  - options: one axis first, raking later | raking from the start
  - proposed: one axis first, raking later
- Q: Is the weight stored as a measure (`sum_weight`) or applied to all sums?
  - why: a stored weight keeps the raw sums inspectable; applied weights keep downstream code unchanged
  - options: stored measure | applied to all sums | both
  - proposed: applied to all sums, as `reweight` does, plus a stored `sum_weight`
- Q: How does the result record that it was reweighted?
  - why: a reweighted histogram must not be mistaken for a raw one, and the target must stay traceable
  - options: metadata attribute | new measure column | none
  - proposed: metadata attribute naming the axis and the target
