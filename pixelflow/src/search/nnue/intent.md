# pixelflow/src/search/nnue

**Is.** The [optimizer's](../intent.md) representation of operations, shared expressions and rules for learned policies.

[Module map](../../../../docs/MODULES.md) · [Exports and backward generation](mod.rs)
· [Guide](guide/intent.md) · [E-graph](../egraph/intent.md)

## Owns
- [Factored features](factored.rs) supply `OpEmbeddings` and shared embedding-space constants.
  A latency-seeded table puts log-scaled [prior cycles](../egraph/cost.rs) in dimension zero.
- [Rule template collection](../egraph/mod.rs) records the [base vocabulary](../math/intent.md).
  `BwdGenerator` generates examples by applying available templates backward to a seed expression.

## Never
- A learned representation cannot confer an equality or mutate a saturation.
  [Candidate guidance](guide/intent.md) ranks rewrite opportunities. The [production optimizer](../egraph/optimizer.rs) uses the deterministic sweep by default.
- Edge counts and variance histograms do not describe all scheduling costs.
  No machine selection or device allocation is performed here.

## Contract
- `pattern_match_arena` and `substitute_template_arena` operate on [IR arenas](../../../../pixelflow/src/ir/arena.rs).
  `RuleTemplates` and `ArenaRuleTemplates` retain the rule positions, including slots without templates.
  `BwdGenConfig` and a seed configure `generate_arena` for the [corpus client](../../../../pixelflow/src/pipeline/tools/corpus_gaps.rs).
- Models observe variance on the materialized expression. Graph-wide facts can differ from the chosen nodes.
  [Pipeline training](../../../../pixelflow/src/pipeline/training/intent.md) owns training workflows and artifacts.

## Enforced by
- [Feature tests](factored.rs) check latency-prior seeding and variance classification.
  [Generator tests](mod.rs) exercise generated pairs. [Extraction tests](../egraph/extract.rs)
  compare the chosen term's variance mix with its materialized arena.

## Behind
- The histogram groups a fold-index-only value with frame-level values.
  It loses binder identity and cannot replace exact [variance](../../../../pixelflow/src/ir/variance.rs).
  The generator defaults to four variable indices. Only two are free spatial coordinates.

## Decided in
[Three learning tasks](../../../../docs/MASTER_PLAN.md#three-different-jobs-for-learning)
· [Cost-model denotation](../../../../docs/compiler/2026-09-01-schedule-cost-model-denotation.md)
· [Benchmark correction](../../../../docs/compiler/2026-09-07-benchmark-correction.md)
