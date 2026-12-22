# pixelflow-codegen/src/web

**Is.** The common lowering and binding layout for browser pixel targets.

## Owns
Canonical uniform slots, captured defaults and contiguous table bytes.
A shader's tables are declared as words (`array<u32>`), so a NaN payload in one
is never canonicalized; a real read reinterprets the word it loaded.
The SIMD128 emitter supports contiguous images and JIT table directories.

The common selector supplies all loops and guarded blocks. SIMD128 reuses
locals by type and keeps outer values live across loop back edges. WGSL
specializes the traversal to one fragment at its sample position.
SIMD128 keeps a lookup (`i8x16.swizzle`) and a bit count (`i8x16.popcnt`); WGSL
has neither and receives both as word arithmetic.

## Never
Do not feed browser compilation through native ISA detection.

## Contract
The JIT preserves the caller's buffer and uniform order. Output rows obey
the supplied pitch and a partial final batch stores only live lanes.
When no lane chooses an arm, its owned computations do not execute.
Mixed masks evaluate both needed arms before blending their results.

## Enforced by
The directory, canonical argument and tail tests in mod.rs and Foldlight parity checks.

## Behind
- The SIMD execution tests require Node.js and run only when ignored tests are enabled.

## Decided in
[PixelFlow architecture](../../../docs/MASTER_PLAN.md).
