# pixelflow-codegen/src/web

**Is.** The common lowering and binding layout for browser targets.

## Owns
Canonical uniform slots, captured defaults and contiguous table bytes.
The SIMD128 emitter supports contiguous images and JIT table directories.

The common selector supplies all loops and guarded blocks. SIMD128 reuses
locals by type and keeps outer values live across loop back edges. WGSL
specializes the traversal to one fragment at its sample position or one
real field value at an integer lattice point. Compute stages bind earlier
outputs as read-only planes and guard the tail of the dispatch grid.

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
