# pixelflow-compiler

**Is.** The procedural macro crate exposing `kernel!` and `kernel_raw!` as a thin wrapper over [pixelflow-frontend](../pixelflow-frontend/intent.md).

[Module map](../docs/MODULES.md) · [Macro entry points and examples](src/lib.rs)
· [Standalone front end](../pixelflow-frontend/intent.md) · [Kernel API](../pixelflow-core/intent.md)

## Owns

- Exposing `#[proc_macro] pub fn kernel` and `#[proc_macro] pub fn kernel_raw` in [src/lib.rs](src/lib.rs),
  converting between `proc_macro::TokenStream` and `proc_macro2::TokenStream` and delegating directly to
  [pixelflow-frontend](../pixelflow-frontend/src/lib.rs).
- Passing the local source path to the front end when the
  [resident linker](../pixelflow-codegen/src/linker/resident/intent.md)
  requests a build-time check of its sibling files.
- Forwarding the `saturation-telemetry` Cargo feature to `pixelflow-frontend/saturation-telemetry`.

## Never

- Never owns parsing, semantic analysis, IR lowering, optimization, or token emission directly; all of
  those live in [pixelflow-frontend](../pixelflow-frontend/intent.md) so standalone AOT tools and CLIs
  use the identical compiler pipeline without `proc-macro = true`.

## Contract

- `kernel!(...)` delegates to `pixelflow_frontend::expand_kernel` (`macro_tier()` optimization).
- `kernel_raw!(...)` delegates to `pixelflow_frontend::expand_kernel_raw` (`Identity`, no optimization).
- Any front-end refusal becomes a spanned `compile_error!` at the offending token.

## Enforced by

- [Integration helpers](tests/common/program.rs) compare written expressions with builders after linking.
- [Binding times](tests/binding_times.rs), [entry calls](tests/entry_calls.rs),
  [derivatives under warps](tests/derivative_under_warp.rs) and [Rust value comparisons](tests/rustc_is_the_oracle.rs)
  exercise generated host APIs end-to-end.

## Behind

- None beyond [pixelflow-frontend](../pixelflow-frontend/intent.md).

## Decided in

[Front-end stages](../docs/compiler/2026-10-22-the-front-ends-stages-are-its-modules.md)
· [KernelRef ABI](../docs/compiler/2026-12-26-kernel-ref-abi.md)
