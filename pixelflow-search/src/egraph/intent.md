# pixelflow-search/src/egraph

**Is.** The [optimizer's](../../intent.md) equality store, bounded rewrite engine and cost-based expression extractor.

[Module map](../../../docs/MODULES.md) · [Exports](mod.rs) · [Optimizer policy](optimizer.rs) · [Runtime client](../runtime.rs)

## Owns
- [Frame algebra](extract/storage/algebra.rs) proves exact alternatives before [storage](extract/storage.rs) admits domain-specific implementations to the same extraction. The [frame planner](../runtime/tiles/frontier.rs) binds the complete winning expression. A class ID alone cannot establish which named call survived. See [compiler paths](../../../docs/COMPILER_PATHS.md).
- [Grouped table reads](extract/grouped.rs) can expose a common [label function](../../../docs/compiler/2026-12-26-bounded-labels.md) that single edits miss. For filtered outputs, [frame storage](extract/storage.rs) nominates direct and sampled substitutions at each common tap address, across readers of each declaration, and across connected families of those uses. These groups belong to one physical problem only. Charge the same effort row and require a strict whole-root improvement. Include inactive users in cycle checks and restore settled costs on rejection.
- [Incremental settlement](../../../docs/compiler/2026-12-25-incremental-settlement.md) charges optional work across both extraction objectives. Local gates see immutable candidate ports. Position-dependent ranks still use the current order.
- [Image pricing](decision/image.rs) ranks complete legal implementations against a new build before row saturation. [Codegen](../../../pixelflow-codegen/src/jit_cache/images.rs) validates the ABI, supplies the measured image properties and rebinds the current inputs. A machine image is a physical alternative. Its presence cannot establish a new algebraic equality.
- [Insertion](insert.rs) checks the [vocabulary](ops.rs) and shares a node memo across the caller and exact expansions. Optional equalities spend the marginal insertion budget of reachable choices.
  The caller root is mandatory. [Alternative seeding](../runtime/alternatives.rs) presents the choices.
- [EGraph](graph.rs) hash-conses nodes, maintains class members, constant and variance facts, and rebuilds congruence after unions. Freezing drops the mutable search indexes and exposes a read-only problem. [Enclosures](enclosure.rs) bound each class's exact value from admitted sets and literals. A comparison of two proven finite, ordered sides may fold. `sin` and `cos` are bounded only inside `TRIG_DOMAIN`. [Decompositions](decomposition.rs) factor a common class out of a sum of weighted monomials. A coefficient is exact or the class is `Unknown`.
- [Rule identity and order](rules.rs) and [saturation limits](saturate.rs) govern the sweep. [Exploration](decision.rs) sets tier, admission order, rule, class and member priorities.
  [Binding selection](../../../docs/compiler/2026-12-22-search-decision-matrices.md#scheduling-legal-bindings) ranks legal substitutions within a root before the runner spends an application.
  The [scoring function](../decision.rs) pairs each named input with its weight. [Coefficient names](decision/coefficients.rs) label the dense `parameters()` vector.
  `SearchModel::with_scheduler` maps a batch of alternatives to one priority per row. The [matrix contract](../../../docs/compiler/2026-12-22-search-decision-matrices.md) defines the columns, ordering, tie rules and training interface.
  [Guard discovery](../runtime/alternatives.rs) checks later masks before pricing a combined guard. Native [guard scheduling](../../../pixelflow-codegen/src/program/join.rs) separately prices
  placing blocks already on the same edge. It cannot discover new equations. [Ordered products](quotient/pricing.rs) expose replayable quotes under backend prices.
  [Allocation rows](decision/allocation.rs) carry a target's register prices. The measuring is codegen's. Runtime adds [fold rules](fold_rules.rs) to the [base rules](../math/intent.md).
  [Column search](traversal.rs) can additionally derive paired reductions.
- [Binding prices and commits](../../../docs/compiler/2026-12-22-search-decision-matrices.md#measured-decision-credit) connect legal alternatives to measured terminal paths in the training build.
  [Peel admission](decision/peel.rs) concerns an optional alternative when halving is legal.
- [Declaration matrices](graph/matrices.rs) project repeated inputs and route ordered outputs. The [opt-in audit](../../../docs/compiler/2026-12-23-rewrite-declarations-as-matrices.md)
  keeps rule identity, checks the original guards and compares both edit previews. [Factoring](../../../docs/compiler/2026-12-23-factoring-as-a-port-projection.md) uses a four-bit projection. Hardware prices belong to extraction and scheduling.
- [Reduction counter rows](decision.rs) share that scoring and observation API. [Code generation](../../../pixelflow-codegen/src/selection.rs) supplies counts only for legal alternatives. Repricing a latch does not rerun saturation.
- [Word cofactors](quotient/keys.rs) combine [sufficient keys](../../../docs/compiler/2026-12-26-word-cofactors.md) for the same e-class and account for other live readers. Only unrestricted word equalities can reach union.
- [Occurrence matching](occurrences.rs) supports [order cells](quotient.rs), [singleton inverse images](fold_rules/fiber.rs) and [digit elimination](quotient/polynomial.rs). [Ordered products](traversal/products.rs) compose
  prime splits and extract a path under supplied prices.

## Never
- A union cannot merge conflicting constants. A [policy](policy.rs) cannot assert equality. A [guided round](guided.rs) rechecks candidates before applying them.
- No rule template names a word operation, a table read or a shift. The runtime [vocabulary](ops.rs) admits `Lookup`, `UAddSat`, `UMin`, `BitMatXor`, `BitMatOr` and the byte dot products, and the folder computes constant words. `RawLookup` is refused in both tiers.
- Time is a safety ceiling. Iteration, minted-class and rule-application counts govern the search result. [Provenance](provenance.rs) is optional and independent of the application counter.

## Contract
- [Local probes](decision/focus.rs) expose ordered operand paths at a decision. They may change prices. The [runner](graph/runner.rs) retains admission, growth and application checks.
- A [backend](mod.rs) explores one term and returns immutable `Alternatives` or an explicit refusal. Each reachable member denotes the same value as its class. Extraction chooses a
  finite expression for the root. Only `native-api` clients can name the mutable native graph.
- `Optimizer` runs a `RuleSet` under a `Budget`. [Extraction](extract.rs) settles a tree candidate. The sharing-aware pass revisits reachable choices under the root price. An alternative
  may cost more in isolation and still win by reusing a producer. A producer disappears from the price only when its last use disappears within that scope. The search stops at a local fixed point. Reprice both settled DAGs with the same
  [cost function](cost.rs) and shape. A tie keeps the tree. Within a class compare the `member` and `member_tie` rows in order. The defaults minimize work first and max-plus
  critical-path latency second. Consumers inherit physical work and latency independently of the two scores. The [fixed point](extract/fixed_point.rs) uses the same pair for
  improvement, pruning and rollback. [Visit priorities](decision/visit.rs) rank classes and members independently in the component and shared root sweeps. These orders leave the dependency order for reader updates intact.
- [Incremental pricing](extract/incremental.rs) uses the [row frontier](../contraction/rows/demand.rs) to batch cuts or update the current demand by reader counts. Alternatives at one cut share demand from other readers. [Propagation](extract/incremental/product.rs) multiplies producers × readers by readers × trials.
  The [sparse panel](../contraction/rows/panel.rs) shares a kernel with [host multiplication](../../../pixelflow-codegen/src/packed.rs). OR preserves shared paths. GF(2) uses XOR and permits the seven-product split.
  Settle nested scopes inside out. [Guards and folds](extract/incremental/guard.rs) pack changed memberships into one word. Price work, directed operands and latency with the same matrix. Settle every winner and invalidate its panel.
- [Guard dominance](extract/incremental/dominance.rs) lets the shared pass reuse a rejection within one refinement. Every selected path from the root to the edit must still cross the same guard. Compare its exported members, their individual work and its critical path. Only unchanged membership with no savings and no shorter path proves rejection independently of outside demand.
  Rebuild dominance each sweep and invalidate changed subgraphs including off-root operand dependencies. Keep signed prices, callbacks, reader traces, active reductions and possible reach pressure on the full trial path.
- Use [full settlement](extract/demand_tests.rs) for changes to loop variance or literal bounds, oversized scoped changes, reach pressure, reader tracing and saturated roots. Differential tests compare trial prices and final choices.
- Settlement and final pricing use the same reach sets for shared work, conditional demand and fold bodies. Settlement can revisit a class. In a completed selection
  every edge is known, so final pricing releases a row after its last operand use. Keep its per-node cost available through other rows. The [reach tests](extract/reach_tests.rs)
  compare against explicit sets and bound the live storage on a long chain.
- A scheduler can order legal work. It cannot change the proof of an equality, relax a budget, override member costs or rerank the result. A runtime scheduler has no persistent graph key. A compatible machine image can win before search.
- Exploration settings partition frozen graphs. Extraction coefficients can reprice the same graph. [Witness replay](witness.rs) records both scores. It reports a tie only when both agree.
- `Selection` requires a member for each reachable class and rejects missing, cyclic or invalid choices. A fold charges bounds once and counts its combines. The DAG price multiplies
  only the work reading this binder by its trip count. Invariant members stay available for sharing with the enclosing scope. The tree baseline repeats the entire body. The default prior for an unknown
  range is 32 trips. A surviving derivative carries a legalization charge. [Demand pricing](extract/demand_tests.rs) separates common and arm-specific conditional work.
- A [Policy](policy.rs) ranks or discards a batch of matched rule groups. Each group preserves every target. Models can inspect local holes, template substitutions and
  procedural changes without class IDs. Only the runner can commit a match. The [NNUE adapter](../nnue/guide/mod.rs) owns embeddings and feature encoding.
- Every cost model reads the same frozen alternatives through [extraction](extract.rs). A new price or lattice reuses the search space. Every selected term carries the winning pass's audit.

## Enforced by
- [IR admission](../../tests/ir_insert.rs), [constant exactness](../../tests/fold_exactness.rs), [saturation stops](../../tests/saturation_stop.rs), [clock ceiling](../../tests/saturation_ceiling_env.rs)
  and [prior regression](../../tests/latency_prior_regression.rs) exercise the public contracts. [Extraction tests](extract.rs) check acyclicity and the memory-bounded objective.
  [Decision tests](decision/tests.rs) change ranking under a fixed application cap and replay scores.

- [Settled DAG pricing](../runtime/tiles/work.rs) checks matrix contraction against extraction at several extents. The
  [cost note](../../../docs/compiler/2026-12-22-expression-cost-is-a-matrix.md) distinguishes spatial support, paid visits and sharing.

## Behind
- Both selection passes are heuristic. The shared pass caps reach sets at 256 MiB and reports `TreeOnly` on exhaustion. A policy skip also reports `TreeOnly` and has no shared-pass statistics. Neither objective promises a globally minimal DAG or predicts native spills. A proven range stops at extraction: selection cannot yet read one, and [representation selection](../representation.rs) runs its own linear analysis. An enclosure is about the exact value. No test fixes what a pruned comparison follows where `f32` rounds across the bound or overflows.

## Decided in
[Search decisions](../../../docs/compiler/2026-12-22-search-decision-matrices.md)
· [Proposed rule kernels and equality coordinates](../../../docs/compiler/2026-12-23-rewrite-rules-are-kernels.md#known-equalities-give-sparse-coordinates)
· [Optimizer laws](../../../docs/DENOTATION.md#8-the-optimizer-and-the-as-if-contract)
· [DAG demand](../../../docs/compiler/2026-09-07-demand-is-a-dag-property.md)
· [Finite folds](../../../docs/MASTER_PLAN.md#inverse-images-of-a-finite-fold)
· [Extraction measurements](../../../docs/results/2026-09-08-class-cap-sweep.md)
