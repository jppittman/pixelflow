# pixelflow-core/src/lattice/backend

**Is.** The boundary between choosing an evaluation domain and executing a field.

## Owns
- `LatticeBackend` specializes scalar kernels for a selected target.
  `LatticeKernel<B>` associates a supported result with its program and
  table. `Collapse` tabulates a prepared CPU demand.
- `Manifold::collapse_into` partitions a row into power-of-two regions.

## Never
- No device clock, actor messages or application state.

## Contract
- `cpu.rs` keeps native and WASI compilation and collapse together.
- `metal.rs` owns Metal compilation. Every target respects the requested extent.

## Enforced by
- `resident_row_respects_nonzero_origins_and_partial_tails` in `../tests.rs`.
- Native lattice tests and the workspace WASI build check.

## Behind
- Resident regions require the caller to supply the shapes before device startup.

## Decided in
`docs/DENOTATION.md` §5 and §6.
