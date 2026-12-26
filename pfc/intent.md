# pfc

**Is.** The standalone ahead-of-time compiler CLI for PixelFlow (`.pf`) source files: a thin binary wiring [pixelflow-frontend](../pixelflow-frontend/intent.md) directly into [pixelflow-codegen::linker](../pixelflow-codegen/src/linker/intent.md) to emit native `.o` relocatable objects and `.dylib`/`.so` shared libraries.

[Module map](../docs/MODULES.md) · [CLI entry](src/main.rs)
· [Standalone front end](../pixelflow-frontend/intent.md) · [Linker](../pixelflow-codegen/src/linker/intent.md)

## Owns

- CLI argument parsing and validation in [src/main.rs](src/main.rs) (`<input.pf>`, `-o <output>`,
  `--extent <W>x<H>`, `--emit obj|shared`, `--format macho|elf`, `--arch aarch64|x86_64`, `--no-ir`).
- Driving the standalone AOT pipeline: `.pf` source -> `compile_pf_source(..., macro_tier())` ->
  `aot::compile` -> `ObjectUnit` (with embedded `WireIr` or opaque `--no-ir`) -> `write_object` /
  `link_shared_object`.

## Never

- Never contains `target_os` or `target_arch` `cfg` checks: host defaults come from
  `ObjectFormat::host()` and `ObjectArch::host()` in [pixelflow-codegen](../pixelflow-codegen/src/mod.rs).
- Never depends on `pixelflow-core`, `pixelflow-graphics`, `pixelflow-runtime`, `pixelflow-compiler`,
  or `pixelflow-search/provenance-journal`.
- Never defines its own parser, lowering, or optimizer pass.

## Contract

- Compiles every entry in a `.pf` file (`F32`, `U32`, or each field of a `Record`) at `--extent`
  into a `v1alpha2` object or shared library exporting `pixelflow_manifest_v1alpha2`.
- `--no-ir` omits embedded `WireIr` so emitted units execute natively while refusing static inlining.
- Returns non-zero exit status with a diagnostic on stderr for invalid arguments, compile errors,
  or object emission failures.

## Enforced by

- CLI parser unit tests in [src/main.rs](src/main.rs).
- End-to-end integration tests in [pf_to_dylib.rs](tests/pf_to_dylib.rs) covering `.pf` -> `.dylib`/`.so`
  dynamic execution parity, `InliningLinker` static inlining parity, cross-target ELF x86-64 `.o`
  emission, and `--no-ir` opaque execution plus `OpaqueRefCannotInline`.

## Behind

- Single-file input only; multi-module `.pf` linking and Stage 1 `.a` static archive bundling
  for compiler self-hosting are planned next.

## Decided in

[KernelRef ABI specification](../docs/compiler/2026-12-26-kernel-ref-abi.md)
