# pixelflow-frontend

**Is.** The standalone PixelFlow (`.pf`) language front end as a regular library crate: it turns `.pf` source text or token streams into lowered `pixelflow_ir::Kernel` values in memory (AOT surface) or Rust token streams that construct those kernels at load time (macro surface).

[Module map](../../../docs/MODULES.md) · [Crate entry](../lib.rs) · [AOT frontend](aot.rs)
· [Proc-macro wrapper](../../../pixelflow-compiler/intent.md) · [IR](../../../pixelflow/src/ir/intent.md)

## Owns

- The [generated library check](../lib.rs) compares a sibling file against
  the digest supplied by the [resident linker](../../../pixelflow/src/codegen/linker/resident/intent.md).
  Its [regression test](tests/front_end.rs) swaps files of the same size.

- [Parsing](parser/intent.md) maps tokens into the [shared vocabulary](ast/intent.md).
  [Analysis](sema/intent.md) checks names, types, calls and binding times and evaluates constants.
- [Lowering](lower/intent.md) walks an entry through a `Site`. [Emission](emit/intent.md) replays
  an arena built at expansion or emits statements that build the result when the host supplies arguments.
- Direct `.pf` [AOT lowering](aot.rs) turns `.pf` source text into `CompiledModule` (`Kernel`s,
  records, evaluated constants and uniform descriptors) without emitting Rust tokens.
- The choice of an [optimizer](../../../pixelflow/src/ir/optimize.rs) for an eligible expansion:
  `macro_tier()` wraps [macro saturation](../../../pixelflow/src/search/intent.md) in `DwrtFree`, and raw
  expansion supplies `Identity` to the same pipeline.

## Never

- Never `proc-macro = true`: AOT tools, CLIs and tests link this crate as an ordinary Rust library.
- Kernel construction never executes a lattice or allocates machine registers.
  [Evaluation](../../../pixelflow/src/lattice/backend/intent.md) and [codegen](../../../pixelflow/src/codegen/intent.md)
  take over once a consumer has a domain and target.
- Per-call argument values never become program constants. A reachable derivative defers optimization
  until after composition.

## Contract

- Macro surface ([mod.rs](mod.rs)): `expand_kernel`, `expand_kernel_raw`, and `macro_tier`.
  Errors become spanned `compile_error!` diagnostics via `syn::Error`.
- AOT surface (`aot.rs`): `compile_pf_source` and `compile_pf_tokens` return `CompiledModule`
  with entries, parameter and uniform schemas, records, and constants, refusing host-only constructs
  with `CompileError`.

## Enforced by

- [Stage tests](tests/intent.md) drive parse, analysis, lowering, expansion and standalone
  `.pf` AOT compilation (`tests/aot.rs`).
- Proc-macro integration tests exercise generated
  host APIs through [pixelflow-compiler](../../../pixelflow-compiler/intent.md).

## Behind

- The front end still optimizes eligible scalar entries at expansion; [emission](emit/intent.md)
  tracks the split between expansion-time and staged construction.
- Standalone `.pf` AOT lowering currently refuses host-only library field returns, kernel-typed
  parameters and contracted entries.

## Decided in

[Front-end stages](../../../docs/compiler/2026-10-22-the-front-ends-stages-are-its-modules.md)
· [Language and binding times](../../../docs/language/2026-09-25-the-language-is-kernel.md)
· [KernelRef ABI](../../../docs/compiler/2026-12-26-kernel-ref-abi.md)

[Crate intent](../../intent.md)
