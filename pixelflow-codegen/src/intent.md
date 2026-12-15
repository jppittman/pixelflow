# pixelflow-codegen/src

**Is.** The target selection boundary of the compiler.

## Owns
- `mod.rs` routes native ISA selection, executable storage and the JIT cache.
- `backend.rs` runs the optimizer and restores canonical argument order for every target.

## Never
- Browser emission must build without native instruction selection or executable pages.

## Contract
- The caller chooses an output target. A browser program can be built on a
  native host or in Wasm using the same optimized graph.

## Enforced by
- The native compile tests and the threaded WASI Foldlight build.

## Behind
- Pixel tile scheduling is still specific to native targets.

## Decided in
[PixelFlow architecture](../../docs/MASTER_PLAN.md).
