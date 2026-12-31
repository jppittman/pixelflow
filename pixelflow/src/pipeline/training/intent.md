# pixelflow/src/pipeline/training

**Is.** The [pipeline's](../intent.md) offline preparation and fitting
of rewrite ordering policies for a bounded [search](../../../../pixelflow/src/search/egraph/intent.md).

## Owns
- [Corpus I/O](corpus.rs) serializes expressions with a format identity.
  [SplitManifest](split.rs) reads [family assignments](../../corpus_split.toml).
  [FenceKey](structural.rs) compares expression structure with literal
  values erased, so changing a constant alone cannot evade a fence.
- [Strict labels](../../bin/gen_strict_labels.rs) record rewrite applications
  and whether their output lies on an extracted derivation. [Return-to-go](r2g.rs)
  defines trajectory targets, pair sampling and checkpoints for the
  [trajectory generator](../../bin/gen_r2g_trajectories.rs).
- [Linear features](guide_linear.rs) map `Record` to `Sample` and a
  `Model` logit. [Bilinear features](guide_bilinear.rs) convert records
  into candidate summaries and checked weights. [Timing labels](mint.rs)
  share normalization with the [benchmark session](../jit_bench.rs).
- [Spherical harmonics](sh_family.rs) and [Bézier](bezier_family.rs)
  provide additional kernel families. [Expression text](factored.rs)
  supports corpus interchange. [Statistics](stats.rs) provides shared
  numerical, correlation and sampling helpers; [evaluation helpers](eval.rs)
  define shared phase-3 tier, loss and stop labels.

## Never
- No fitting in a compile or training on held-out examples. Preserve family
  boundaries and record feature and checkpoint identity with comparisons.
- The [search guide](../../../../pixelflow/src/search/nnue/guide/intent.md)
  can change what fits the budget. Proof of equality belongs to the rules.
  The timing label, strict derivation label and trajectory return answer
  different questions. None establishes end-to-end speed on its own.

## Contract
[Module declarations](mod.rs) require the `training` feature. The
[linear](../../bin/train_guide.rs), [bilinear](../../bin/train_guide_bilinear.rs)
and [return](../../bin/train_guide_r2g.rs) trainers consume these formats.
`Fence<T: HoldoutSide>` builds from a corpus directory. Its sealed side
markers select only DEV or FINAL.

## Enforced by
- [Split tests and compile-fail example](split.rs) reject overlap and
  invalid sides. [Structural tests](structural.rs) check literal erasure.
  [Mint tests](mint.rs) require a sentinel for time correction.
- Check training and scoring agreement with the [linear](../../bin/skew_test_linear_guide.rs)
  and [bilinear](../../bin/skew_test_bilinear_guide.rs) comparisons.

## Behind
December 2026. The sealed holdout fence has tests. The [budget evaluator](../../bin/phase3_at_budget_eval.rs),
[bilinear evaluator](../../bin/phase3_bilinear_eval.rs) and trajectory generator
each build a separate index of TRAIN keys to reject evaluation overlap.
The direction of that check matters. Comments still name a removed
generator and quarantine oracle. Check the
[claims ledger](../../../../docs/results/2026-09-07-claims-ledger.md) before
drawing conclusions from the historical guide reports.

## Decided in
[Guide and extraction roles](../../../../docs/MASTER_PLAN.md#three-different-jobs-for-learning) ·
[Cost model domain](../../../../docs/archive/plans/2026-08-17-cost-model-domain.md) ·
[Trajectory design](../../../../docs/archive/plans/2026-09-01-guide-return-to-go.md) ·
[Bilinear registration](../../../../docs/archive/plans/2026-09-02-bilinear-guide-registration.md) ·
[Module index](../../../../docs/MODULES.md)
