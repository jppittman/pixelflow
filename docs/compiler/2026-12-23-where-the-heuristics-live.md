# Where do the compiler's heuristics live?

**Status:** `Inventory`.
**Created:** 2026-12-23.
**Scope:** every numeric constant in `pixelflow-ir`, `pixelflow-search`,
`pixelflow-compiler` and `pixelflow-codegen` outside tests.
**Builds on:** [search decision matrices](2026-12-22-search-decision-matrices.md).

The goal is one table a tuner can read, perturb and write back, covering every
choice the compiler makes by preference. That table is
[`SearchModel::coefficients()`](../../pixelflow-search/src/egraph/decision/coefficients.rs).
This page says what is in it, what still is not, and which constants never
should be.

## The test

A constant is a **heuristic** if changing it can change which correct program
is emitted, and no value of it is wrong. Everything else is one of:

- **A fact**: an encoding field, a register number, a page size, a format's
  significand width, an identity's coefficient.
- **An approximation**: the minimax polynomials and the range reduction in
  [passes](../../pixelflow-ir/src/passes.rs). These trade accuracy, so they are
  fitted against an error bound, never against time.
- **A limit**: a bound on memory, proof size or time. A tuner that could raise
  one would be buying speed with a crash or an unbounded compile.

`pixelflow-compiler` holds no heuristic. Its constants are names, spellings, a
nesting limit and the edit distance of a "did you mean".

## In the table

| Rows | Decides |
|---|---|
| `exploration.*` | Tier, class and application allowance, rule, class, member and expansion order |
| `costs.extraction.*` | Which member represents a class, demand of unknown guards, trips of unknown folds, whether the second pass runs |
| `calls.*` | Offer an application's body to the graph or hold it. Direct evaluation, a plane or reuse |
| `columns.*`, `sweep.*`, `traversal.*`, `temporal.*` | Product search, sweep order, tiles, repeated frames |
| `allocation.*` | Loop carries, the registers a body keeps, evictions |

`allocation.*` is new with this page. The register allocator's choices were
constants in codegen: per-tier spill and pool weights, two reserves and an
ordering written as an enum. They are now
[five rows](../../pixelflow-search/src/egraph/decision/allocation.rs), with each
tier's carry row in [`prices.rs`](../../pixelflow-codegen/src/prices.rs). The
defaults emit the same bytes. A trial model given to `compile_term_with_schedule` now also reaches
the guard decision, which used to read the target's static vector whatever model
was passed. The allocator's trips for a fold with a value bound are
`costs.extraction.trips`, the row extraction priced the same fold with.

## In a table of their own

| Table | Why apart |
|---|---|
| [`PlatformCostVector`](../../pixelflow-ir/src/cost.rs) | Measured cycles per operation, with `branch_cycles` and `guard_edge_min_work`. One row per target, with its own `to_array` export |
| [`Rates` and `Admission`](../../pixelflow-search/src/egraph/quotient/pricing.rs) | Ordered products. 64-bit weights, exported by `rows()` |
| [Guide weights](../../pixelflow-search/src/nnue/guide/intent.md) | Learned, and trained by their own loop |

## Heuristics still in the code

In the order worth doing.

| Where | Constant | What it decides |
|---|---|---|
| [Column interleave](../../pixelflow-codegen/src/selection.rs) | `COLUMN_BATCHES` (2 on aarch64, else 1) | Vectors per trip of the column loop |
| [CPU bands](../../pixelflow-codegen/src/jit_cache.rs) | `DEFAULT_BAND_ROWS` = 8 | Rows per worker claim |
| [Metal runs](../../pixelflow-codegen/src/metal/mod.rs) | `RUN_ROWS` = 4 | Rows per thread on a tile |
| [Depth penalty](../../pixelflow-search/src/egraph/cost.rs) | `depth_threshold`, `depth_penalty` | Off in production. `member_tie.critical_path` says the same thing better, so delete it rather than move it |
| [Rebuild batch](../../pixelflow-search/src/egraph/graph/runner.rs) | `PARTIAL_REBUILD_ITEMS` = 256 | Deduplication against time per rule |

### Inlining

An application (`Kernel::at`) and a bare reference (`Kernel::by_ref`) are both
inlined by the e-graph. The name and its expansion share an e-class, and
extraction picks one by the callee's price on this lattice. `calls.open` and
`calls.hold` decide first whether the expansion is worth offering.
[`frame`](../../pixelflow-search/src/runtime/tiles/applications.rs) is where a
program enters that search.

A reference whose body holds another name must be opened to reach the inner one,
so extraction has no leaf to keep. If its linked body is worth opening, the
program is also optimized with its units apart, and the model's total work picks
between the two. In a probe of 108 small nested forms, opening alone was cheaper
on 46 and dearer on 13. Choosing keeps the 46 and none of the 13.

References that stay out of the search are optimized apart and linked: a lone
name, a body not worth opening, and any name in a program a derivative or an
open binder rules out. There [`ENode::Ref`](../../pixelflow-search/src/egraph/cost.rs)
is priced 0, and that is right. Charging a unit its body's cost was tried on 144
forms: it lowered the total of none and raised four by 1 to 3%, because the DP
charges each mention and the link emits the body once.

No name compiles to a machine call. A held body is spliced in, so "hold" is
charged for compile effort, and nothing yet charges for code size or for a call.

## Limits, which stay constants

`HARD_MINTED_LIMIT`, `CLASSICAL_CLASS_CEILING`, `SHARED_DAG_PASS_BYTE_BUDGET`,
the wall-clock safety ceiling, `MAX_ARMS`, `MASK_DEPTH`, `SPINE_LIMIT`,
`MAX_TERMS`, the refinement pass limit, `MAX_FRAME` and `MAX_NARROW_SLOTS`.
`DIRTY_TRACKING_MAX_DEPTH` looks like a dial and is a claim about the rule set:
too low a value silently skips matches.

## What learning needs next

The rows make a policy data. They do not say what a better one is. A fit needs
measured time per alternative with whole kernels held out, as the
[decision matrix page](2026-12-22-search-decision-matrices.md#export-a-replayable-example)
sets out. The allocator is the place to be most careful: static counts of its
memory traffic have [failed to predict time](../archive/plans/2026-09-01-register-allocation-escape-hatches.md)
three times.
