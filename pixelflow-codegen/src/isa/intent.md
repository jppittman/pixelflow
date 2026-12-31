# pixelflow-codegen/src/isa

**Is.** The process-wide native CPU target, a tier and a set of optional features. The [compiler](../intent.md) uses the tier to instantiate a machine and fix its vector width, and the features to choose instructions.

[Module map](../../../docs/MODULES.md) · [Detection and tier names](mod.rs) · [Machine implementation](../emit/intent.md)

## Owns
- The [x86-64 probe](x86_64.rs) requires AVX2 and FMA. AVX-512 adds F, DQ and BW.
  The [AArch64 probe](aarch64.rs) supplies NEON. Each answers with the host's widest tier.
- [`FEATURES`](mod.rs) has one row for each feature no tier implies: the narrowest tier it needs, its CPUID name and its probe.
  `Target` is a tier and a set of them. `Target::with` is the one way in and refuses a feature the tier cannot have.
  `Isa::guaranteed` is a tier with none.
- `target()` reads the probe and `PIXELFLOW_ISA` on first use; `isa` is private to `pixelflow-codegen` (no public API exposes, names, or branches on the host ISA). A `OnceLock` makes the result stable
  for every subsequent compile and lookup in the [process cache](../jit_cache.rs).

- The target's [cost vector](../../../pixelflow-ir/src/cost.rs) supplies operation,
  guard and carry prices. NEON and AVX2 use the neutral carry weights
  `[2, 1, 0, 2]` for reloads, pool reads, idioms and latch stores. AVX-512
  uses `[3, 1, 0, 3]`. Optional CPU features change operation prices only.
  Wasm SIMD128, Metal and WebGPU keep neutral carry columns and use their
  own storage mechanisms.
- [SearchModel::from_cost_model](../../../pixelflow-search/src/egraph/decision.rs)
  seeds `allocation.carry` from this vector. The native emitter reads the
  resulting [model](../prices.rs), including any subsequent trial coefficients.
  The tier also supplies [counter prices](mod.rs). Uncalibrated tiers keep the sample
  counter on equal prices. The [schedule](../program/counters.rs) owns eligibility.

## Never
- No public API exposes `Isa`, `Target`, or a host-ISA check; callers resolve host implementations through seam constructors (`ImplTarget::host`, matching `ObjectTarget::host` and `PlatformPixel`).
- Compiler flags and build-host features cannot choose the running process's tier.
  A host below the floor, an unknown override or a request the host cannot execute triggers a diagnostic panic.
- The ISA probe owns no register layout or instruction encoding, and names no operation. What a feature makes native is
  `feature_ops` in the [emitter](../emit/mod.rs).
- No combination of features is named or listed outside tests. [Wasm](../web/intent.md) uses SIMD128
  independently. A browser artifact can be created without this probe.

## Contract
- `Isa::ALL` enumerates the tiers available to [ahead-of-time emission](../aot.rs), which uses what each guarantees.
  `PIXELFLOW_ISA` names a target override: a tier, then `+feature` for
  each in any order. `avx512` has none. Parsing trims whitespace and ignores ASCII case, and a refusal names the offending part.
- An unset override selects the widest runnable tier with every feature the host has. A host supporting both x86 tiers can request `avx2`.
  The [native machine](../emit/mod.rs) dispatches on the target and supplies `vector_bytes`.
  `jit_vector_bytes()` exposes 32 bytes for AVX2, 64 for AVX-512 and 16 for NEON.

## Enforced by
- [Local tests](mod.rs) hold the process to the target it was asked for, a host to what its CPU reports and its tier can have,
  and every feature to a tested profile. They round-trip names and refuse bad ones.
  The exhaustive matches of the emitter require a decision for each tier and each feature.
- [Cross-tier tests](../../tests/cross_tier.rs) start another process to get a fresh override.
  [The ISA matrix](../../../xtask/src/main.rs) runs checks under explicit tiers, and the word suites for CPUs with optional features.
  `PROFILES` and that matrix hold the feature sets of real CPUs, not every combination.

## Behind
- The matrix runner also maintains tier feature information. A tier change must be checked against both lists, and so must the profiles.
  The first detection remains an ambient input to the native pipeline.

## Decided in
[ISA at startup](../../../docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md)
· [Optimizer inputs](../../../docs/DENOTATION.md#8-the-optimizer-and-the-as-if-contract)
