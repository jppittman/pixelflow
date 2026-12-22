# pixelflow-search/src/nnue

**Is.** The [optimizer's](../../intent.md) representation of operations, shared expressions and rules for learned policies.

[Module map](../../../docs/MODULES.md) · [Exports and backward generation](mod.rs)
· [Guide](guide/intent.md) · [E-graph](../egraph/intent.md)

## Owns
- [Factored features](factored.rs) supply `OpEmbeddings`, `PeSlot` and the ordered `CostEdge` stream.
  A latency-seeded table puts log-scaled [prior cycles](../egraph/cost.rs) in dimension zero.
  A position slot clamps effective depth to its representation's range.
- `walk_cost_dag` records the first visit to a child with its operation. A later use records
  a parent-to-`Var` edge. `EdgeTrace` lets consumers inspect that policy without walking the DAG themselves.
- [Rule template collection](../egraph/mod.rs) records the [base vocabulary](../math/intent.md).
  `BwdGenerator` generates examples by applying available templates backward to a seed expression.

## Never
- A learned representation cannot confer an equality or mutate a saturation.
  [Candidate guidance](guide/intent.md) ranks rewrite opportunities. [Whole-term reranking](../egraph/extract.rs)
  is a separate interface. The [production optimizer](../egraph/optimizer.rs) enables neither by default.
- Edge counts and variance histograms do not describe all scheduling costs.
  No machine selection or device allocation is performed here.

## Contract
- `pattern_match_arena` and `substitute_template_arena` operate on [IR arenas](../../../pixelflow-ir/src/arena.rs).
  `RuleTemplates` and `ArenaRuleTemplates` retain the rule positions, including slots without templates.
  `BwdGenConfig` and a seed configure `generate_arena` for the [corpus client](../../../pixelflow-pipeline/src/bin/corpus_gaps.rs).
- `Extraction::chosen_variance` observes the selected expression via the four-bucket histogram.
  [Pipeline training](../../../pixelflow-pipeline/src/training/intent.md) owns training workflows and artifacts.

## Enforced by
- [Feature tests](factored.rs) check edge reuse, depth clamping and variance classification.
  [Generator tests](mod.rs) exercise generated pairs. [Extraction tests](../egraph/extract.rs)
  compare the chosen term with the feature stream of its materialized arena.

## Behind
- The histogram groups a fold-index-only value with frame-level values.
  It loses binder identity and cannot replace exact [variance](../../../pixelflow-ir/src/variance.rs).
  The generator defaults to four variable indices. Only two are free spatial coordinates.

## Decided in
[Three learning tasks](../../../docs/MASTER_PLAN.md#three-different-jobs-for-learning)
· [Cost-model denotation](../../../docs/compiler/2026-09-01-schedule-cost-model-denotation.md)
· [Benchmark correction](../../../docs/compiler/2026-09-07-benchmark-correction.md)
