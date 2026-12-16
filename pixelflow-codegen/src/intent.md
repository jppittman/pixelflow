# pixelflow-codegen/src

**Is.** The target selection boundary of the compiler.

## Owns
- `pipeline.rs` validates extracted column products against the scheduled reduction and its memory guards before native selection.
- `mod.rs` routes native ISA selection, executable storage and the JIT cache.
- `backend.rs` runs the optimizer and restores canonical argument order for every target.
- `schedule.rs` legalizes a lattice traversal and determines loop nesting and arm ownership.
- `selection.rs` walks the guarded schedule once for any target implementing
  `Selection`. Native CPU, Wasm SIMD128 and scalar shaders supply the target operations.
- `shader.rs` selects one GPU sample. Its `Dialect` implementations provide
  WGSL and Metal syntax and resource bindings. Both use the same mask
  rules as AVX-512 and keep branch-local work under the shared guards.

## Never
- Browser emission must build without native instruction selection or executable pages.

## Contract
- The caller chooses an output target. A browser program can be built on a
  native host or in Wasm using the same optimized graph.

## Enforced by
- The native compile tests and the threaded WASI Foldlight build.

## Behind
- GPU selection currently assumes one sample per invocation of the shared shader body.

## Decided in
[PixelFlow architecture](../../docs/MASTER_PLAN.md).
