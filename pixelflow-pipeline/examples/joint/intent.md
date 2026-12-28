# Joint timing credit

**Is.** The [measurement lab's](../../intent.md) offline experiment for learning
which legal compiler decisions improve execution time under a search budget.

[Module map](../../../docs/MODULES.md) · [Exports](mod.rs) · [Commands and measurement methods](guide.md)

## Owns
- [The entry point](../joint_credit.rs) dispatches measurement, fitting and replay.
- [Attention training](guide.md#scheduled-training-products) supplies legal
  update directions and signed credit to the shared matrix scheduler.
- [Frame trials](frames/local.rs) move one row or a pair at a time while
  reusing the same inputs and already-compiled plans.
- [The fitter](frames/fit.py) chooses sparse ordered paths from training
  observations and checks the resulting full schedule on the same workloads.

## Never
- Never let validation or Rime observations select training columns.
- Keep rule legality, extraction, allocation and the fixed application
  ceiling in the compiler. A learned preference cannot assert equality.
- Avoid crediting identical plans for differences in noisy timing samples.

## Contract
The [decision registry](../../../pixelflow-search/src/egraph/decision/coefficients.rs)
owns revision membership and fixed search limits. [Training and replay](guide.md#register-a-decision-once)
use its exact names and ordering. [Audit tests](decision_registry_test.py) exercise
extensions and reject damaged tables.

Compare complete programs at the same shape, target and limits. Charge
all work in the measured region, including binding when timing packed
frames. Report preparation time separately. Track changed outputs.

### Pair interactions
Use the [four corners](guide.md#pair-interactions) of two interventions in
one context. A useful combination can have two individually harmful moves.

### Learning pair interactions during the fit
The [whole-corpus comparison](../../../docs/compiler/2026-12-26-corpus-objective.md)
connects local proposals, pure query reuse, archive identity, measured
execution and checkpoint publication in both CPU platform fits.

[Recheck nominations](guide.md#learning-pair-interactions-during-the-fit)
against the current incumbent before accepting a joint change.
See [Finding interacting compiler decisions](../../../docs/compiler/2026-12-25-decision-dependencies.md) for the shared training evidence and timing contract.

### Decision-local frame training
[The local procedure](guide.md#decision-local-frame-training) uses ordered
operand probes at actual compiler decisions. A deployment trace must
separate gate checks, winners, changed code and execution gains.

## Enforced by
[Joint tests](frames.rs) check that a sibling producer stays live when
one table becomes too expensive. [Matched-credit tests](train/attention/matched.rs)
guard against attributing a result to an intervention in a different context.

## Behind
Some stages still use the enclosing kernel root. The [first local fit](../../../docs/results/2026-12-24-local-attention.md)
covers a subset of the free rows and has limited transfer to real scenes.

## Decided in
[Decision matrices](../../../docs/compiler/2026-12-22-search-decision-matrices.md) ·
[Compiler paths](../../../docs/COMPILER_PATHS.md) · [Frame policy](../../../docs/results/2026-12-24-frame-policy.md)

### Reuse and fresh compilation

[Image pricing](guide.md#code-reuse-on-large-producers) pairs a compatible
resident image with fresh search on the same producer and grid. Charge
setup once and every actual fill. Keep legal binding checks in the compiler.
The [producer study](../../../docs/results/2026-12-24-reuse-attention.md)
uses independent checkpoints for each assumed execution count.
