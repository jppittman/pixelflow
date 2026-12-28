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
| `exploration.*` | Tier, class and application allowance, rule, class, member, binding and expansion order |
| `exploration.rebuild` | Worklist items processed after a productive rule, before mandatory full closure at sweep exit |
| `costs.extraction.*` | Which member represents a class, demand of unknown guards, trips of unknown folds, whether the second pass runs |
| `calls.*` | Offer an application's body to the graph or hold it. Direct evaluation, a plane or reuse |
| `columns.*`, `sweep.*`, `traversal.*`, `temporal.*` | Product search, sweep order, tiles, repeated frames |
| `boundary.*` | Native invocation cost and whether repeated bindings share an implementation |
| `interleave.*`, `runs.height` | Column vector grouping and Metal run height |
| `allocation.*` | Loop carries, reserves, evictions, physical placement, slot reuse, destructive ties, recomputation and order |

`allocation.*` is new with this page. The register allocator's choices were
constants in codegen: per-tier spill and pool weights, two reserves and an
ordering written as an enum. They are now
[allocation rows](../../pixelflow-search/src/egraph/decision/allocation.rs).
The [platform vector](../../pixelflow-codegen/src/isa/intent.md) supplies each
tier's initial carry weights. Later trial coefficients take precedence. The
defaults emit the same bytes. A trial model given to `compile_term_with_schedule` now also reaches
the guard decision, which used to read the target's static vector whatever model
was passed. The allocator's trips for a fold with a value bound are
`costs.extraction.trips`, the row extraction priced the same fold with.

## One model with several decision heads

A head here means the rows that compare alternatives at one decision.
The [same model](../../pixelflow-search/src/egraph/decision.rs) supplies
their parameters. Keep the units and the legal alternatives local.

| Decision | Competing alternatives | Evidence for fitting |
|---|---|---|
| Exploration | Rules, target nodes and [legal bindings](2026-12-22-search-decision-matrices.md#scheduling-legal-bindings) | Paired continuations at equal remaining budgets, including search time |
| Extraction | Reachable acyclic DAGs in one frozen graph | Shared work, target code and paired execution times |
| Scheduling | Call placement, traversal, storage and loop schedules | Extent, demand, reuse horizon, setup and steady execution |
| Native lowering | Legal counters, carries and evictions | Downstream emission time and hardware execution |

For offline learning, join observations by compile, graph snapshot,
decision and candidate. Record the chosen action, actual commit or
rejection, budget remaining, model version, final artifact and measured
outcome. Compare a matched continuation with and without that action.
Use independent starts for each budget. This permits earlier choices to
receive credit without extracting mid-search. Hold out entire workload
families before tuning any head.

[Measured decision credit](2026-12-22-search-decision-matrices.md#measured-decision-credit)
joins binding commits to timed continuations in a bounded experiment.
[Definition placement](2026-12-22-search-decision-matrices.md#measuring-allocator-decisions)
fits two more rows from single-site allocator forks. Neither experiment
installs learned weights in production. Across the other heads, observing
a score still leaves the work of joining
the winning action and its downstream effects to the final artifact.

### Binding coverage

The binding row covers 37 of the 68 runtime rule instances. Single-result
rules, existence checks and two proofs of an identical edit need no ranking.
Preserve algebraic guards and binder scope at the matcher. For distinct
legal edits expose the stream through `Rewrite::scheduled` and add a test
that reverses the committed choice with one rewrite slot. See the
[math rules](../../pixelflow-search/src/math/intent.md) and
[fold admission](../../pixelflow-search/src/egraph/decision/peel.rs).
Partial rebuild work after productive rules uses `exploration.rebuild`.
The full closure required before extraction remains mandatory.

## In a table of their own

| Table | Why apart |
|---|---|
| [`PlatformCostVector`](../../pixelflow-ir/src/cost.rs) | Per-operation prices, `branch_cycles`, `guard_edge_min_work` and initial `allocation.carry` weights. One row per target, with its own `to_array` export |
| [`Rates` and `Admission`](../../pixelflow-search/src/egraph/quotient/pricing.rs) | Ordered products. 64-bit weights, exported by `rows()` |
| [Guide weights](../../pixelflow-search/src/nnue/guide/intent.md) | Learned, and trained by their own loop |

## Heuristics still in the code

In the order worth doing.

| Where | Constant | What it decides |
|---|---|---|
| [CPU bands](../../pixelflow-codegen/src/jit_cache.rs) | `DEFAULT_BAND_ROWS` = 8 | Rows per worker claim |
| [Depth penalty](../../pixelflow-search/src/egraph/cost.rs) | `depth_threshold`, `depth_penalty` | Off in production. `member_tie.critical_path` says the same thing better, so delete it rather than move it |


### Inlining

[Closed application search](../COMPILER_PATHS.md#what-competes-at-a-native-boundary)
offers exact bodies beside names, shares repeated definitions where eligible,
and prices the retained invocation at its demand. Native admission uses
`calls.open` and `calls.hold` as a priority input. Flat compilation can
still decline to offer a body on price. CPU worker claims remain a shared
runtime contract across codegen, image rendering and the scene scheduler.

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
