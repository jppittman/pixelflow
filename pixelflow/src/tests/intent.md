# pixelflow internal tests

**Is.** The internal compiler integration test suite for [pixelflow](../../intent.md).

[Module map](../../../docs/MODULES.md) · [Crate intent](../../intent.md) · [Module entry](mod.rs)

## Owns

- End-to-end compiler, IR, e-graph, codegen, and linker tests that require access to private compiler modules.

## Never

- Never exported outside the `pixelflow` crate.

## Contract

- Compiles and runs under `cargo test -p pixelflow --lib`.

## Enforced by

- `cargo test -p pixelflow --lib` and `bazel test //pixelflow:pixelflow_test`.

## Behind

- Lives under `#[cfg(test)] mod tests;` in `pixelflow/src/lib.rs` so compiler internals remain `pub(crate)`.

## Decided in

[Denotation](../../../docs/DENOTATION.md) · [Master plan](../../../docs/MASTER_PLAN.md)
