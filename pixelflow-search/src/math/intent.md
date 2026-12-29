# pixelflow-search/src/math

**Is.** The [optimizer's](../../intent.md) collection of rewrites that preserve meaning on each operation's supported domain.

[Module map](../../../docs/MODULES.md) · [Rule assembly](mod.rs)
· [E-graph](../egraph/intent.md) · [Rule templates](../nnue/intent.md)

## Owns
- `all_math_rules` assembles [algebra](algebra.rs), [parity](parity.rs), [trigonometry](trig.rs),
  [exponentials](exp.rs), [powers](power.rs) and [guarded matrix declarations](laws.rs). `all_rules` appends [fusion](fusion.rs)
  and the [chain rule](../egraph/derivative.rs). Their order is part of the [rule fingerprint](../egraph/rules.rs).
- When several operand bindings produce different edits, expose them to
  [binding selection](../../../docs/compiler/2026-12-22-search-decision-matrices.md#scheduling-legal-bindings)
  through [Rewrite::scheduled](../egraph/rewrite.rs). The rule owns legality.
  The exploration model owns the choice. Confirm that changing the row can
  change the actual commit while preserving the application budget.
- `ConstantFold` implements literal evaluation. Both a saturation rewrite and specialization of known
  inputs use the same evaluation checks. A proven literal mask can discard an unreachable branch
  even if the surviving expression still has open arguments.

- [Separation](separation.rs) builds a fresh, journaled proof with a positive arithmetic allowlist. It derives
  unrestricted mixed partials before restricting the slices. The [rank tests](../../../pixelflow-pipeline/tests/separation.rs)
  construct the expected expression only after discovery. This is an analytic experiment outside the normal rule set.
- [Frontier](../runtime/tiles/frontier.rs) shares the literal semantics of `ConstantFold` when specializing a fixed argument.

## Never
- An operation's latency or a training score cannot establish an equation.
  [Extraction](../egraph/extract.rs) chooses among alternatives only after their admission.
- Respect the [IR operation classification](../../../pixelflow-ir/src/kind.rs) for platform-specific folds.
  Ties, signed zero, NaN-sensitive extrema and reciprocal estimates need individual treatment.
  A comparison produces a mask. An arbitrary real bit pattern cannot select an arm as a mask.
- [Inflation](inflate.rs) and [experimental rewrites](round2_rules.rs) stay outside `all_rules`.

## Contract
- A [Rewrite](../egraph/rewrite.rs) declares its possible root shapes and proposes actions on matches.
  The [saturation engine](../egraph/graph.rs) checks and commits unions.
- Integer and even exponent guards require exact integer values. Taking the square root of a square
  returns the magnitude. Quotient cancellation assumes the original denominator is defined and nonzero.
  A bound inferred from a particular tile belongs only to the specialized graph for that tile.
- The ordered base collection includes the math declarations, three fusion rules and one derivative rule.
  `RuleSet::runtime` adds the absolute fusions (`absolute_fusion_rules`), which need a target's prices,
  and the [finite-fold rewrites](../egraph/fold_rules.rs) separately.
  A model using the base vocabulary must verify its rule identities before scoring.

## Enforced by
- [Root-shape coverage](../../tests/root_shapes.rs), [rule order](../egraph/rule_order.rs) and
  [constant agreement](../../tests/fold_exactness.rs) check admission, ordering and conflicting facts.
- [Folder cases](algebra.rs) cover exceptional inputs and masks. [Pairwise tests](pict_rewrite_tests.rs)
  compare optimized expressions with the originals at finite sample points under several cost models.

## Behind
- The finite-point sweep samples agreement. It cannot establish domain conditions for every rewrite,
  particularly near non-finite values. `Rewrite` exposes root shapes but has no general domain proof.

## Decided in
[As-if contract](../../../docs/DENOTATION.md#8-the-optimizer-and-the-as-if-contract)
· [Rewrite law](../../../docs/archive/plans/2026-09-02-optimizer-api.md)
· [Mask semantics](../../../docs/DENOTATION.md#4-mask-and-the-conditional)
