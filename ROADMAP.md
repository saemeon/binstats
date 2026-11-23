# Roadmap
Statistics on binned distributions on any engine, and their Dash viewer.

## In progress
## Todo
## Review
- [ ] [Reweighting to external targets](#reweighting-to-external-targets)
## Ideas
- Uncertainty of binned statistics (`docs/histogram.md` §9, not built yet)

## Topics

#### pandas 3
done when: the test suite passes on pandas 3 and the `pandas<3` pin is removed
- 21 tests fail on pandas 3 (row order and dtypes).

#### Reweighting to external targets
done when: `binstats.reweight` takes a target table as `ref` (one axis, joint cells, raking over several margins), the tests with hand-computed values and the engine parity tests pass, and `docs/histogram.md` describes it
Idea (owner, via the corp-labour session, 2026-11-23): upweight subgroups that the data under-represent. This is post-stratification: weight each cell of one axis by target share / observed share (for example wage bands against the FSO earnings survey, company size against STATENT). Every count and sum in the cell is multiplied by the weight, as in `binstats.reweight`, but the reference is an external target, not a level in the data. `reweight` already covers the internal reference versions (base year, average over all years, chain-linked). Several targets at once is raking (iterative proportional fitting). Consumer: corp-labour ROADMAP item "Coverage and reweighting".
Conditions: the axis means the same in the data and in the target (net against gross for wage bands; for growth, an axis fixed before the outcome); it fixes representation only along that axis (missing at random within cells); the weights stay fixed or move slowly, else the reweighting moves the growth rate.
Design (owner, 2026-11-23, logged in `devdocs/log.md`):
- API: one function, no new name. `reweight(h, group=, ref=, along=)`; `ref` also takes a target table. One axis: `group="wage"`, `ref=<frame>`. Several axes: `group=["wage", "size"]` with one frame over the joint cells (exact) or a dict `{axis: frame}` of margins (raking). `along` is optional with a target table; None treats the whole histogram as one level.
- Observed share: parameter `observed="level" | "pooled"`, default `"level"`. Level: each level of `along` matches the target exactly. Pooled: one factor per cell from the shares over all levels, so the sample's own composition changes pass through. Each level keeps its total weight.
- Targets: fixed (no `along` column in the target) or per level (an `along` column). A time-varying target must name every level of `along` (exact match, else raise); the caller fills the gaps.
- Raking: in scope. Tolerance `tol=1e-10` on the largest margin share error, `max_iter=100`, raise if not converged.
- Weights: applied to every summed measure, as `reweight` does; no stored weight column.
- Record: none in the frame (Polars and Spark frames have no metadata); the caller names the result.
- Validation: `strict=True` raises when target shares do not add up to 1, a cell with weight has no target row, or a target row with share > 0 has no observed weight; `strict=False` drops those cells and rows and rescales the target over the common cells.
- Target form: a frame in any library with the key columns of the group axes, optionally the `along` column, and `share`; edges match the bins exactly. Shortcut: a dict `{level: share}` for one category axis.
- Engines: pandas, Polars eager and lazy, Spark. Any target table collects the cell totals (`along` × group axes, histogram-sized) once, computes the factors eagerly and joins them back lazily.
