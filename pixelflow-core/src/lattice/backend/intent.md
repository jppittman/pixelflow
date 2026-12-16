# pixelflow-core/src/lattice/backend

**Is.** The boundary between choosing an evaluation domain and executing a field.

## Owns
- `LatticeBackend` specializes scalar kernels for a selected target.
  `LatticeKernel<B>` associates a supported result with its program and
  table. `Collapse` tabulates a prepared CPU demand.
- `SampleLine` executes a prepared row on the CPU or through a linked entry point.

## Never
- No device clock, actor messages or application state.
- No native compiler dependency for linked row execution.

## Contract
- `cpu.rs` keeps native compilation and collapse together. `metal.rs` owns device compilation.
- `wasm.rs` binds private arguments before the first pull. A partial final
  batch writes only the requested samples.

## Enforced by
- `linked_row_respects_nonzero_origins_and_partial_tails` in `../tests.rs`.
- Native lattice tests in `../tests.rs` and the workspace Wasm build check.

## Behind
- Browser programs are compiled by the host exporter. The browser can run
  linked programs but cannot yet lower a new kernel in process.

## Decided in
`docs/DENOTATION.md` §5 and §6.
