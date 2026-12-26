# pixelflow-frontend/src/emit

**Is.** The [macro stage](../../intent.md) that emits Rust constructors for kernels, records, numbers and library values.

[Module map](../../../docs/MODULES.md) · [Emission interface](mod.rs)
· [Lowering sites](../lower/intent.md) · [Kernel clients](../../../pixelflow-core/intent.md)

## Owns
- [Host generation](host.rs) implements `emit_kernel` over an [analyzed block](../sema/intent.md).
  It preserves visibility, emits visible constants, checked number constructors and `repr(C)` records,
  and generates field selectors for record results. Helpers are bound by the lowering walk.
- [Arena replay](arena.rs) emits one construction per reached node, preserving shared subexpressions
  across roots. [Staged generation](staged.rs) writes lowering steps as Rust statements for the host call.
- Parameter metadata, default values and generated `Args::write_into` follow declaration order.
  Host entry guards check count arguments against `Fold::EXACT_BOUND` before lane conversion.

## Never
- [Machine emission](../../../pixelflow-codegen/src/emit/intent.md) is downstream of evaluation.
  Macro expansion produces Rust tokens and uses no ISA, lattice shape or presentation format.
- Do not optimize one field in isolation and lose sharing among record roots.
  Do not convert per-call values to constants when rebuilding an arena.

## Contract
- A closure yields a kernel or a closure returning one. Ordinary entries return `Kernel` or
  `RecordKernel<R>`. [Signature classification](../ast/def.rs) determines eligibility for an `Args` record.
- `entry_arena` offers a single expansion root to the [chosen optimizer](../lib.rs).
  A changed expression is relinked to preserve the declared uniforms. A declined or unchanged result
  keeps the lowered arena. A record replays the union of roots and defers field selection.
- Staged kernel arguments accept `Into<Kernel>` and are admitted before application.
  A word entry exposes `at` returning `Bits` and `kernel` for composition.
  Library fields supply conversions, `select` and `at`. Their scalar coordinates and masks retain captured tables.

## Enforced by
- [Front-end tests](../tests/front_end.rs) observe optimizer calls and generated shapes.
  [Binding times](../../../pixelflow-compiler/tests/binding_times.rs), [word results](../../../pixelflow-compiler/tests/word_entry.rs),
  [number declarations](../../../pixelflow-compiler/tests/number_types.rs) and [library fields](../../../pixelflow-compiler/tests/library_field.rs)
  compile and exercise the resulting API.

## Behind
- `arena::node` and the staged `Site` both describe IR calls in tokens.
  Replay must also handle rewritten nodes, while staged construction can depend on host arguments.

## Decided in
[Front-end stages](../../../docs/compiler/2026-10-22-the-front-ends-stages-are-its-modules.md)
· [Macro optimization](../../../docs/archive/plans/2026-09-08-macro-tier-is-arena-native.md)
· [Staging](../../../docs/language/2026-10-25-kernel-staging-and-rectangular-folds.md)
