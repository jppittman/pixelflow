# pixelflow-codegen/src/isa

**Is.** The process-wide native CPU tier used by the [compiler](../intent.md) to instantiate a machine and fix its vector width.

[Module map](../../../docs/MODULES.md) · [Detection and tier names](mod.rs) · [Machine implementation](../emit/intent.md)

## Owns
- The [x86-64 probe](x86_64.rs) requires AVX2 and FMA. AVX-512 adds F, DQ and BW.
  The [AArch64 probe](aarch64.rs) supplies NEON. Each lists runnable tiers in preference order.
- `detect()` reads the probe and `PIXELFLOW_ISA` on first use. A `OnceLock` makes the result stable
  for every subsequent compile and lookup in the [process cache](../jit_cache.rs).

## Never
- Compiler flags and build-host features cannot choose the running process's tier.
  A host below the floor, an unknown override or a request the host cannot execute triggers a diagnostic panic.
- The ISA probe owns no register layout or instruction encoding. [Wasm](../web/intent.md) uses SIMD128
  independently. A browser artifact can be created without this probe.

## Contract
- `Isa::ALL` enumerates the targets available to [ahead-of-time emission](../aot.rs).
  `Isa::name` gives the override spelling. Parsing trims whitespace and ignores ASCII case.
- An unset override selects the widest runnable tier. A host supporting both x86 tiers can request `avx2`.
  The [native machine](../emit/mod.rs) dispatches on `Isa` and supplies `vector_bytes`.
  `jit_vector_bytes()` exposes 32 bytes for AVX2, 64 for AVX-512 and 16 for NEON.

## Enforced by
- [Local tests](mod.rs) check the detected tier against the probe and round-trip names.
  The exhaustive machine dispatch requires a decision for each variant.
- [Cross-tier tests](../../tests/cross_tier.rs) start another process to get a fresh override.
  [The ISA matrix](../../../xtask/src/main.rs) runs checks under explicit tiers.

## Behind
- The matrix runner also maintains tier feature information. A tier change must be checked against both lists.
  The first detection remains an ambient input to the native pipeline.

## Decided in
[ISA at startup](../../../docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md)
· [Optimizer inputs](../../../docs/DENOTATION.md#8-the-optimizer-and-the-as-if-contract)
