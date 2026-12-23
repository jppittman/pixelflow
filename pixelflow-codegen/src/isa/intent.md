# pixelflow-codegen/src/isa

**Is.** The process-wide native CPU target, a tier and its optional extensions. The [compiler](../intent.md) uses the tier to instantiate a machine and fix its vector width, and the extensions to choose instructions.

[Module map](../../../docs/MODULES.md) · [Detection and tier names](mod.rs) · [Machine implementation](../emit/intent.md)

## Owns
- The [x86-64 probe](x86_64.rs) requires AVX2 and FMA. AVX-512 adds F, DQ and BW.
  The [AArch64 probe](aarch64.rs) supplies NEON. Each lists runnable targets in preference order.
- `Target` pairs a tier with the extensions it can have. No tier implies GFNI, so the x86-64 probe reads it separately.
  `Isa::guaranteed` is a tier with none.
- `target()` reads the probe and `PIXELFLOW_ISA` on first use, and `detect()` is its tier. A `OnceLock` makes the result stable
  for every subsequent compile and lookup in the [process cache](../jit_cache.rs).

## Never
- Compiler flags and build-host features cannot choose the running process's tier.
  A host below the floor, an unknown override or a request the host cannot execute triggers a diagnostic panic.
- The ISA probe owns no register layout or instruction encoding. [Wasm](../web/intent.md) uses SIMD128
  independently. A browser artifact can be created without this probe.

## Contract
- `Isa::ALL` enumerates the tiers available to [ahead-of-time emission](../aot.rs), which uses what each guarantees.
  `target_name()` gives the override spelling. An override names a target exactly: `avx512` has no extension and
  `avx512+gfni` has one. Parsing trims whitespace and ignores ASCII case.
- An unset override selects the widest runnable tier with every extension the host has. A host supporting both x86 tiers can request `avx2`.
  The [native machine](../emit/mod.rs) dispatches on the target and supplies `vector_bytes`.
  `jit_vector_bytes()` exposes 32 bytes for AVX2, 64 for AVX-512 and 16 for NEON.

## Enforced by
- [Local tests](mod.rs) check the detected target against the probe, round-trip names and hold a bare tier name to its guarantee.
  The exhaustive machine dispatch requires a decision for each variant.
- [Cross-tier tests](../../tests/cross_tier.rs) start another process to get a fresh override.
  [The ISA matrix](../../../xtask/src/main.rs) runs checks under explicit tiers, and the word suites once more per tier with GFNI.

## Behind
- The matrix runner also maintains tier feature information. A tier change must be checked against both lists.
  The first detection remains an ambient input to the native pipeline.

## Decided in
[ISA at startup](../../../docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md)
· [Optimizer inputs](../../../docs/DENOTATION.md#8-the-optimizer-and-the-as-if-contract)
