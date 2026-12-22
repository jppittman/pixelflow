# pixelflow-search/src/nnue/guide

**Is.** A policy that scores available rewrite applications for one round of guided saturation.

[Module map](../../../../docs/MODULES.md) · [Learned representations](../intent.md)
· [Guide trait and summaries](mod.rs) · [E-graph](../../egraph/intent.md)

## Owns
- `SaturationGuide::score_candidates` scores a batch of `CandidateSummary` values.
  Each summary includes the rule identity and embedding, neighboring operations, budget fraction,
  matched class size and expression size. [Candidate discovery](../../egraph/candidate.rs) supplies the facts.
- [Linear policies](linear.rs) include candidate, return and per-rule controls.
  [Bilinear scoring and training](bilinear.rs) can model interactions between rule and context.
  [Seeded diversity](diversity.rs) hashes the seed and candidate for a repeatable random score.
- [Accumulation](accumulator.rs), [head scoring](scoring.rs) and [backpropagation](scoring/backward.rs)
  implement the private feature calculations. `GuideError` reports invalid model data.

## Never
- A summary lends no graph or mutable class. Only the [guided runner](../../egraph/guided.rs)
  can recheck and commit an offered rewrite. A high score cannot authorize a new equality.
- This interface ranks rule applications. It cannot rank completed extractions, price a machine call
  or decide whether to expand a [named expression](../../runtime/tiles/applications.rs).
- The [production optimizer](../../egraph/optimizer.rs) installs no guide.
  [Training](../../../../pixelflow-pipeline/src/training/intent.md) supplies weights explicitly.

## Contract
- Return one finite score per candidate. The runner checks count and finiteness. The default
  [guided order](../../egraph/decision.rs) takes higher scores first with stable ties. A custom
  row can also weigh priority, matches and class size. Every candidate is rechecked before use.
- Learned weights must match the ordered [rule vocabulary](../../egraph/rules.rs) by fingerprint.
  A same-length reorder fails validation. [Training](../../../../pixelflow-pipeline/src/bin/train_guide_bilinear.rs)
  and [evaluation](../../../../pixelflow-pipeline/src/bin/phase3_bilinear_eval.rs) construct policies explicitly.

## Enforced by
- [Runner tests](../../egraph/guided.rs) exercise deduplication and application budgets.
  [Linear](linear.rs) and [bilinear](bilinear.rs) tests reject mismatched vocabularies.
  [Representation tests](scoring/representation.rs) check that context can reorder rules in the
  bilinear model and that an additive context term alone cannot do so.

## Behind
- The trait constrains mutation. It cannot prove that each rewrite preserves meaning or that the policy
  improves extracted DAG cost. [Benchmark corrections](../../../../docs/compiler/2026-09-07-benchmark-correction.md)
  limit what can be inferred from older guide experiments.

## Decided in
[Guide neutrality](../../../../docs/DENOTATION.md#8-the-optimizer-and-the-as-if-contract)
· [Candidate context](../../../../docs/compiler/2026-09-01-guide-candidate-context.md)
· [Bilinear experiment](../../../../docs/archive/plans/2026-09-02-bilinear-guide-registration.md)
