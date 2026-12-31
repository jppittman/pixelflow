# pixelflow-search

**Is.** The optimizer that explores equivalent kernel expressions and prices a selected computation for its evaluation domain.

[Module map](../docs/MODULES.md) · [Crate API](src/lib.rs) · [IR](../pixelflow-ir/intent.md) · [Codegen](../pixelflow-codegen/intent.md)

## Owns

- [Axis support](../docs/compiler/2026-12-28-axis-support.md) determines which reusable factors fit a frame table and what they cost.

- [Certify scalar representations](src/representation.rs) against the declared
  output error before pricing. [Bit projections](src/representation/projection.rs)
  compose only GF(2)-linear maps on an already certified fixed-point word.
- [Mathematical rewrites](src/math/intent.md), [e-graph saturation and extraction](src/egraph/intent.md)
  and [research features](src/nnue/intent.md). The [production optimizer](src/egraph/optimizer.rs)
  uses deterministic exploration and the latency prior by default.
- [Runtime optimization](src/runtime.rs) handles named units, application search, a cache of frozen
  saturations and extraction at the requested lattice shape. Closed sites share a caller job.
  Repeated implementations have separate roots and retain each binding.
  `seed_with_witness` keeps scalar node identities and uses the same [conditional alternatives](src/runtime/alternatives.rs)
  as runtime jobs before the first application. Named programs require the runtime unit walk.
- [Application planning](src/runtime/tiles/applications.rs) offers selected exact expansions beside
  priced opaque calls. Exact search can expose parents and composed coordinates. Ordinary terminal
  bodies compete on work, literal arguments and shared factors before the insertion budget is spent.
  Repeated-frame planning can also consider an offered read. It accounts for
  surviving readers before crediting eliminated work. [Tile selection](src/runtime/tiles.rs)
  asks the target's `PixelCost` which traversals it supports and retains rows on a tie.
  For one rectangle the [sweep comparison](src/runtime/tiles/sweep.rs) prices repeated X
  work, repeated Y work, mixed work and latency, and vector stores. [Codegen](../pixelflow-codegen/src/program/intent.md)
  supplies the actual SIMD width and binding constraints before scheduling.
- [Work](src/runtime/tiles/work.rs) and [retained summaries](../pixelflow-ir/src/operations.rs) share fold accounting.
  [Contract columns once per target](tests/symbolic_prices.rs) and price the four bound rows per extent.
  The [coefficient table](src/egraph/decision/coefficients.rs) exports weights and accepts checked updates.
  The [decision matrix](src/runtime/tiles/cache_cost.rs) exposes the inputs behind call and storage choices.
  [Frontier](src/runtime/tiles/frontier.rs) accounts for last readers when choosing intermediate results.

## Never
- An estimate cannot establish an equation. A read offered by [lattice materialization](../pixelflow-core/src/lattice/materialize.rs)
  must satisfy its reconstruction contract. Search cannot substitute a filtered sample as an exact equality.
- Machine instructions, register allocation and device resources belong to [target implementations](../pixelflow-codegen/src/intent.md).
  The [saturation guide](src/nnue/guide/intent.md) can prioritize or discard proposed rewrites.

## Contract
- [Saturate](src/saturate_pass.rs) implements `Optimize`. The [macro caller](../pixelflow-compiler/src/lib.rs)
  uses template vocabulary without a lattice and can keep a declined term. `runtime::optimize_runtime`
  returns `OptimizationError` for a declined required unit or failed derivative lowering.
  `optimize_runtime_with_search` carries [SearchModel](src/egraph/decision.rs) through nested jobs.
  `optimize_runtime_with_model` overrides only [call and storage prices](src/runtime/tiles/cache_cost.rs).
  Exploration and the admitted expansions contribute to the saturation cache key.
  [Temporal](src/runtime/temporal.rs) and [traversal](src/runtime/tiles/traversal.rs) rows price
  legal schedules. The [scoring function](src/decision.rs) checks every dot product for overflow.
- `RowSearch` shares ordinary extraction across native tiers within a build. Product folds depend on the
  requested width. [Native rows](../pixelflow-codegen/src/pipeline.rs) and [AOT](../pixelflow-codegen/src/aot.rs)
  supply the traversal constraints.
- `saturation_cache_stats` reports a structure and policy cache with default limits of 256 keys and
  a soft 24 MiB. Threads that reach a new structure together each saturate it, and the first graph is kept. A hit still requires selection and restoring current bindings. Compiled code has a
  [separate cache](../pixelflow-codegen/src/jit_cache.rs).

## Enforced by
- [Runtime tests](src/runtime.rs) exercise unit closure, current bindings, eviction and deterministic output.
  [Application tests](src/runtime/tiles/applications.rs) cover sharing, opening decisions and captured identities.
- [Budget tests](tests/production_budget_determinism.rs), [telemetry checks](tests/growth_telemetry_determinism.rs)
  and the [journal boundary](../scripts/check-provenance-journal-scope.sh) protect the production search.
- [Bind-time comparison](src/runtime/tiles/uniform_strip.rs) has an [end-to-end test](../pixelflow-core/tests/uniform_strip.rs).
  The [separation experiment](../pixelflow-pipeline/tests/separation.rs) tests a proof before consulting its oracle.

## Behind
- An opaque call limits which work enters the caller's saturation. A selected closed site
  can survive to an actual call through the [NEON row ABI](../docs/COMPILER_PATHS.md#what-competes-at-a-native-boundary).
  Flat paths still link their residual definitions.

## Decided in
[Search decisions](../docs/compiler/2026-12-22-search-decision-matrices.md) · [Replayable example](examples/decision_rows.rs) ·
[Operation counts](../docs/compiler/2026-12-22-expression-cost-is-a-matrix.md) · [Entry points](../docs/COMPILER_PATHS.md) ·
[As-if contract](../docs/DENOTATION.md#8-the-optimizer-and-the-as-if-contract)
· [Composition and linking](../docs/language/2026-09-09-composition-is-linking.md)
· [Inlining during extraction](../docs/MASTER_PLAN.md#inlining-during-extraction)
· [Shared search and target decisions](../docs/MASTER_PLAN.md#shared-search-and-target-decisions)

[Expression grouping](src/contraction.rs) prices legal expansions with the target opcode model. [Packed row schedules](src/contraction/rows.rs) price traversals and recursive splits separately, tracking peak temporary words for each legal plan. Neither picker runs candidates during compilation.
