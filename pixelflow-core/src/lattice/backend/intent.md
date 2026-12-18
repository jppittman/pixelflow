# pixelflow-core/src/lattice/backend

**Is.** The boundary between choosing an evaluation domain and executing a field.

## Owns
- `LatticeBackend` specializes scalar kernels for a selected target.
  `LatticeKernel<B>` associates a supported result with its program and
  table. `Collapse` tabulates a prepared CPU demand.
- Native CPU bake and collapse partition dense output by linear offset. Each worker recovers global indices for partial rows and complete bands. WASI keeps one range on the calling thread.

## Never
- No device clock, actor messages or application state.

## Contract
- `cpu.rs` keeps native and WASI compilation and collapse together.
- `metal.rs` owns Metal compilation. `webgpu.rs` owns browser WebGPU compilation. Every target respects the requested extent.
- `ProductBackend` in `../quotient.rs` assigns prices and prepares an ordered
  set of fields. Layout and per-pull argument resolution stay shared.

## Enforced by
- `resident_row_respects_nonzero_origins_and_partial_tails` in `../tests.rs`.
- Native lattice tests and the workspace WASI build check.

## Behind
- Resident regions require the caller to supply the shapes before device startup.

## Decided in
`docs/DENOTATION.md` §5 and §6.
