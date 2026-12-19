# pixelflow-codegen/src/webgpu

**Is.** The browser WebGPU device backend for compiled scalar, packed, and surface grids.

## Owns
- Browser WebGPU compilation, resource upload, render-pass/compute dispatch, and pipeline lifetimes across the `webgpu` WASI import seam (`mod.rs`).
- Reuses `wgsl.rs` and `shader.rs` for fragment and compute WGSL emission.

## Never
- Choose application frame cadence, DOM layout, or presentation policy.

## Contract
- `Program::compile` and `Program::pixels` compute `f32` and `u32` planes over the lattice; `Program::rgba` renders directly to `Surface`.
- `Staged` keeps captured tables bound. `Batch` borrows snapshots and earlier outputs through a single submission. Only the last plane crosses back to WASI.
- Report compilation and device execution failures to the caller.

## Enforced by
- `wgsl.rs` unit tests, WASI compilation checks, and `scripts/check-cfg-encapsulation.sh`.

## Behind
- Hardware GPU execution requires a browser with WebGPU; host unit tests cover WGSL emission.

## Decided in
- `docs/MASTER_PLAN.md` and `docs/DENOTATION.md`.
