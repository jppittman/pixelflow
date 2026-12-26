# pixelflow-frontend/src/sema

**Is.** The [front end](../../intent.md) stage that checks an entire kernel block before its entries can become terms.

[Module map](../../../docs/MODULES.md) · [Analysis interface](mod.rs)
· [Parsed vocabulary](../ast/intent.md) · [Lowering](../lower/intent.md)

## Owns
- [Block analysis](analyze.rs) collects declarations, signatures, number ranges and generated names.
  Its private `Ty` distinguishes `f32`, `bool`, `u32`, `usize`, named numbers, records, library fields and kernels.
- [Body analysis](body.rs) checks lexical scope, argument types and per-path kernel moves.
  A choice checks each arm from the same incoming state. A kernel moved on either path is unavailable after the join.
- [Constant evaluation](consts.rs) rounds each real operation to `f32`, checks count arithmetic, and
  classifies fold bounds. [Call analysis](calls.rs) rejects cycles among helpers and entries.

## Never
- Methods and operators arrive resolved by the [parser](../parser/intent.md).
  No expression arena or machine instruction is built here.
- A comparison yields a mask. A scalar cannot stand in for that mask. Arithmetic requires projection
  from a record. Moving a kernel inside a repeated fold body is refused.
- A library owns the meaning of its field literals, selection and placement. No pixel format is built into `Ty`.

## Contract
- `analyze(KernelDef)` returns an `AnalyzedKernel` containing the definition, evaluated constants and ranges,
  or a spanned error. An item block needs an entry. Helpers take coordinates explicitly.
- `parameters` gives the binding order used by [emission](../emit/intent.md).
  `Parameter` distinguishes scalar, count and record. `Scalar` describes one flattened uniform.
- An expected word or library field can set `LiteralLift` before rounding.
  `range_bounds` uses `RangeScope` to distinguish `Count::Known` from `Count::Name`.
  Known bounds must fit exact fold indices. A per-call count is checked when supplied.

## Enforced by
- [Stage tests](../tests/sema.rs) cover type and binding refusals.
  [Calls between entries](../../../pixelflow-compiler/tests/entry_calls.rs) and [kernel parameters](../../../pixelflow-compiler/tests/kernel_typed_parameters.rs)
  exercise call semantics. [A non-graphics field](../../../pixelflow-compiler/tests/library_field.rs) checks contextual literal conversion.

## Behind
- Analysis validates each range without storing its classification on the fold.
  The [lowering walk](../lower/walk.rs) calls `range_bounds` again in the same constant environment.

## Decided in
[Analysis boundary](../../../docs/compiler/2026-10-22-the-front-ends-stages-are-its-modules.md)
· [Typed arena](../../../docs/language/2026-10-17-the-arena-is-typed.md)
· [Kernel staging and rectangular folds](../../../docs/language/2026-10-25-kernel-staging-and-rectangular-folds.md)
