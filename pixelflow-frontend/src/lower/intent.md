# pixelflow-frontend/src/lower

**Is.** One walk over a checked entry that builds terms through a `Site` chosen for the time its arguments become available.

[Module map](../../../docs/MODULES.md) · [Front end](../../intent.md)
· [Site and fold bounds](mod.rs) · [Semantic analysis](../sema/intent.md)

## Owns
- The [walk](walk.rs) resolves [lexical bindings](../ast/scopes.rs) and produces a `Value` containing
  one term or an ordered set of record fields. A `let` shares its term across uses. `with` computes its
  coordinates in the outer scope and restores the earlier coordinates after the body.
- `lower_entry` binds ordinary scalars as uniforms. `lower_with` lets staged word and library-field
  constructors supply their scalar bindings. Count and record uniforms follow declaration order.
  Kernel arguments are admitted after the entry's own parameters.
- `inline` evaluates same-block entry and helper arguments in the caller and walks the body in a fresh
  frame. It preserves the open fold depth so a callee cannot capture the caller's index.

## Never
- Same-block substitution here precedes [runtime search](../../../pixelflow-search/intent.md).
  It cannot decide a machine call boundary, unroll a reduction or select a physical register.
- [IR library operations](../../../pixelflow-ir/src/library.rs) and [arena binding](../../../pixelflow-ir/src/arena.rs)
  supply the meaning of a step. Derivative projections remain terms for later composition.

## Contract
- [Expansion](site.rs) uses arena IDs and an uninhabited argument type. `Expansion::lower` returns
  the arena, roots and uniform scalars. A supplied kernel cannot be admitted at expansion.
- [Staged](../emit/staged.rs) implements the same `Site` with identifiers for generated statements.
  `apply` applies an admitted kernel at two terms. `warp` places an existing value at another point.
- `FoldBound` distinguishes a known endpoint from a value. The site opens one placeholder per nested
  fold and closes it after its body. Exceeding `KERNEL_BINDER_CAPACITY` reports a spanned error.

## Enforced by
- [Walk tests](../tests/lower.rs) cover coordinate restoration and fold depth through helpers.
  [Builder parity](../../../pixelflow-compiler/tests/the_library_is_the_builders.rs), [fold parity](../../../pixelflow-compiler/tests/fold_is_kernel_over.rs)
  and [kernel arguments](../../../pixelflow-compiler/tests/kernel_typed_parameters.rs) compare the generated programs with public constructions.

## Behind
- Fold classification runs in both analysis and lowering. [Token emission](../emit/intent.md) still needs
  separate operations for replaying an existing arena and recording a staged construction.

## Decided in
[Location of the walk](../../../docs/compiler/2026-10-22-the-front-ends-stages-are-its-modules.md)
· [Application and names](../../../docs/DENOTATION.md#2-application-names-and-parameters)
· [Fold bounds](../../../docs/language/2026-10-20-a-bound-is-a-value.md)
