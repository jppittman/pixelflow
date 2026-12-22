# pixelflow-compiler/tests/common

**Is.** A shared set of expression and sample comparisons for integration tests of [public macro expansions](../../intent.md).

[Module map](../../../docs/MODULES.md) · [Test helpers](mod.rs) · [Front-end unit tests](../../src/tests/intent.md)

## Owns
- Two observations of a constructed kernel. `assert_same_program` compares linked canonical expressions.
  `bake` evaluates a single sample. A test chooses the observation that fits the promised behavior.
- `x()` and `y()` build coordinate kernels. `AT` supplies the asymmetric point `(3.0, 5.0)` so a
  swapped coordinate is visible in tests that evaluate a sample.

## Never
- A canonical key comparison cannot establish the equality of captured data or default values.
  It also cannot establish every algebraic equivalence between different expressions.
- A single sample cannot establish structural sharing or agreement over the domain.
  Use explicit rebinding or additional domain checks when those are the property being tested.

## Contract
- An integration binary includes the helpers with `mod common` and selects what it uses.
  [Kernel linking](../../../pixelflow-ir/src/kernel.rs) expands both expressions before
  [canonicalization](../../../pixelflow-ir/src/key.rs). The assertion compares only `canonical().key`.
- [CPU evaluation](../../../pixelflow-core/src/lattice/backend/cpu.rs) supplies `Lattice::eval_at`.
  Neither comparison depends on a private front-end representation.

## Enforced by
- [Builder parity](../the_library_is_the_builders.rs) compares the macro and library paths.
  [Kernel parameters](../kernel_typed_parameters.rs) use both structural and sample checks.
  [Item blocks](../items_block.rs), [slider construction](../slider.rs) and
  [Rust comparisons](../rustc_is_the_oracle.rs) exercise the helpers from separate test binaries.

## Behind
- [Placement comparisons](../at_is_contramap.rs) repeat the linked-key helper locally.
  [Fold comparisons](../fold_is_kernel_over.rs) instead compare the whole canonical result
  before linking. These observations answer different questions about the program.

## Decided in
[Testing observable behavior](../../../docs/process/2026-10-13-tests-check-the-as-if-contract.md)
· [Composition and linking](../../../docs/language/2026-09-09-composition-is-linking.md)
· [Application and arguments](../../../docs/DENOTATION.md#2-application-names-and-parameters)
