# pixelflow-compiler

**Is.** The procedural macro front end that turns a kernel language block into Rust items or an expression that builds the kernel it denotes.

[Module map](../docs/MODULES.md) · [Macro entry points and examples](src/lib.rs)
· [IR](../pixelflow-ir/intent.md) · [Kernel API](../pixelflow-core/intent.md)

## Owns

- Parse bounded scalar entries and pass domains and error budgets to representation selection before emission.
- [Parsing](src/parser/intent.md) maps tokens into the [shared vocabulary](src/ast/intent.md).
  [Analysis](src/sema/intent.md) checks names, types, calls and binding times and evaluates constants.
- [Lowering](src/lower/intent.md) walks an entry through a `Site`. [Emission](src/emit/intent.md) can replay
  an arena built at expansion or generate statements that build the result when the host supplies arguments.
- The choice of an [optimizer](../pixelflow-ir/src/optimize.rs) for an eligible expansion.
  `kernel!` uses `DwrtFree` around [macro saturation](../pixelflow-search/intent.md).
  `kernel_raw!` supplies `Identity` to the same pipeline.

## Never
- Kernel construction does not execute a lattice or allocate machine registers.
  [Evaluation](../pixelflow-core/src/lattice/backend/intent.md) and [codegen](../pixelflow-codegen/intent.md)
  take over once a consumer has a domain and target.
- Per-call argument values cannot become program constants. A reachable derivative defers optimization
  until after composition. The raw macro leaves later runtime optimization available.

## Contract
- Both macros use `front_end`. An error becomes a spanned compile diagnostic via `syn::Error`.
  A closure produces a kernel or a closure returning one. Items expose entries, number and record types
  and visible constants. Calls to helpers and entries inside the same block bind expressions directly.
- A scalar root available at expansion can be optimized. A record result preserves its roots together
  for later field demand. Kernel-parameter, word and library-field entries use staged construction.
  See [packed colors](../pixelflow-graphics/src/colors.rs) and [coordinate warps](../pixelflow-graphics/src/warp.rs).

## Enforced by
- [Stage tests](src/tests/intent.md) drive parse, analysis, lowering and expansion.
  [Integration helpers](tests/common/program.rs) compare written expressions with builders after linking.
- [Binding times](tests/binding_times.rs), [entry calls](tests/entry_calls.rs),
  [derivatives under warps](tests/derivative_under_warp.rs) and [Rust value comparisons](tests/rustc_is_the_oracle.rs)
  exercise generated host APIs.

## Behind
- The front end still optimizes eligible scalar entries at expansion. The language plan also discusses
  staging optimization until an instance is known. [Emission](src/emit/intent.md) describes the current split.

## Decided in
[Front-end stages](../docs/compiler/2026-10-22-the-front-ends-stages-are-its-modules.md)
· [Language and binding times](../docs/language/2026-09-25-the-language-is-kernel.md)
· [Application](../docs/DENOTATION.md#2-application-names-and-parameters)
· [Two term phases](../docs/compiler/2026-12-14-one-term-two-phases.md)
