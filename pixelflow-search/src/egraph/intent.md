# pixelflow-search/src/egraph

**Is.** The [optimizer's](../../intent.md) equality store, bounded rewrite engine and cost-based expression extractor.

[Module map](../../../docs/MODULES.md) · [Exports](mod.rs)
· [Optimizer policy](optimizer.rs) · [Runtime client](../runtime.rs)

## Owns
- [Insertion](insert.rs) checks the [vocabulary](ops.rs) and shares a node memo across the caller
  and exact expansions. Optional equalities spend the marginal insertion budget of reachable choices.
  The caller root is mandatory. [Alternative seeding](../runtime/alternatives.rs) presents the choices.
- [EGraph](graph.rs) hash-conses nodes, maintains class members, constant and variance facts, and
  rebuilds congruence after unions. Freezing drops the mutable search indexes and exposes a read-only problem.
- [Rule identity and order](rules.rs) and [saturation limits](saturate.rs) govern the sweep.
  [Exploration](decision.rs) sets tier, admission order, rule, class and member priorities.
  The [scoring function](../decision.rs) pairs each named input with its weight.
  [Coefficient names](decision/coefficients.rs) join observations to the model for tuning.
  [Guard discovery](../runtime/alternatives.rs) checks later masks before pricing a combined guard.
  Native [guard scheduling](../../../pixelflow-codegen/src/program/join.rs) prices placing blocks on the same edge.
  [Ordered products](quotient/pricing.rs) expose replayable quotes under backend prices.
  [Allocation rows](decision/allocation.rs) carry a target's register prices. The measuring is codegen's.
  Runtime adds [fold rules](fold_rules.rs) to the [base rules](../math/intent.md).
  [Column search](traversal.rs) can additionally derive paired reductions.
- [Code generation](../../../pixelflow-codegen/src/selection.rs) prices legal reduction counters
  with the same [scoring and observation API](decision.rs) without rerunning saturation.
- [Occurrence matching](occurrences.rs) supports [order cells](quotient.rs), [singleton inverse images](fold_rules/fiber.rs)
  and [digit elimination](quotient/polynomial.rs). [Ordered products](traversal/products.rs) compose
  prime splits and extract a path under supplied prices.

## Never
- A union cannot merge conflicting constants. A [guide](../nnue/guide/intent.md) cannot assert equality.
  A [guided round](guided.rs) rechecks candidates before applying them.
- No rule template names a word operation, a table read or a shift. The runtime [vocabulary](ops.rs)
  admits `Lookup`, `UAddSat`, `UMin`, `BitMatXor` and `BitMatOr`, and the folder computes constant words. `RawLookup` is refused in both tiers.
- Time is a safety ceiling. Iteration, minted-class and rule-application counts govern the search result.
  [Provenance](provenance.rs) is optional and independent of the application counter.

## Contract
- `Optimizer` runs a `RuleSet` under a `Budget`. [Extraction](extract.rs) settles a tree candidate.
  The sharing-aware pass runs by default. Reprice both settled DAGs with the same
  [cost function](cost.rs) and shape. A tie keeps the tree. Within a class compare the
  `member` and `member_tie` rows in order. The defaults minimize work first and max-plus
  critical-path latency second. Consumers inherit physical work and latency independently
  of the two scores. The [fixed point](extract/fixed_point.rs) uses the same pair for
  improvement, pruning and rollback.
- Settlement and final pricing use the same reach sets for shared work, conditional
  demand and fold bodies. Settlement can revisit a class. In a completed selection
  every edge is known, so final pricing releases a row after its last operand use.
  Keep its per-node cost available through other rows. The [reach tests](extract/reach_tests.rs)
  compare against explicit sets and bound the live storage on a long chain.
- Exploration settings partition frozen graphs. Extraction coefficients can reprice the same
  graph. [Witness replay](witness.rs) records both scores. It reports a tie only when both agree.
- `Selection` requires a member for each reachable class and rejects missing, cyclic or invalid choices.
  A fold charges bounds once, its body per trip and its combines. The default prior for an unknown
  range is 32 trips. A surviving derivative carries a legalization charge.
  [Demand pricing](extract/demand_tests.rs) separates common and arm-specific conditional work.
- A `Reranker` can inspect whole extractions on a live search graph. Frozen runtime extraction
  rejects that configuration. [Learned features](../nnue/intent.md) can observe a settled term.

## Enforced by
- [IR admission](../../tests/ir_insert.rs), [constant exactness](../../tests/fold_exactness.rs),
  [saturation stops](../../tests/saturation_stop.rs), [clock ceiling](../../tests/saturation_ceiling_env.rs)
  and [prior regression](../../tests/latency_prior_regression.rs) exercise the public contracts.
  [Extraction tests](extract.rs) check acyclicity and the memory-bounded objective.
  [Decision tests](decision/tests.rs) change ranking under a fixed application cap and replay scores.

- [Settled DAG pricing](../runtime/tiles/work.rs) checks matrix contraction against extraction at several extents. The
  [cost note](../../../docs/compiler/2026-12-22-expression-cost-is-a-matrix.md) distinguishes spatial support, paid visits and sharing.

## Behind
- Both selection passes are heuristic. The shared pass caps reach sets at 256 MiB and reports `TreeOnly`
  on exhaustion. A policy skip also reports `TreeOnly` and has no shared-pass statistics.
  Neither objective promises a globally minimal DAG or predicts native spills.

## Decided in
[Search decisions](../../../docs/compiler/2026-12-22-search-decision-matrices.md)
· [Optimizer laws](../../../docs/DENOTATION.md#8-the-optimizer-and-the-as-if-contract)
· [DAG demand](../../../docs/compiler/2026-09-07-demand-is-a-dag-property.md)
· [Finite folds](../../../docs/MASTER_PLAN.md#inverse-images-of-a-finite-fold)
· [Extraction measurements](../../../docs/results/2026-09-08-class-cap-sweep.md)
