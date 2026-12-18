# pixelflow-graphics/src/render

**Is.** A [scene](scene.rs) captures the bindings of a compiled color field for one
frame. `SceneLattice::compile_scene` plans reuse of static expressions on
CPU, Metal, and WebGPU. `SceneProgram::bind` supplies changing values.

## Owns
- Byte order: `Pixel::packed_shifts` says which byte holds which channel;
  `PlatformPixel` is the platform's format.
- The pack via `ColorCube` in `kernel!` (`packed_kernel`): `×255`, clamp, truncate, shift, or; a
  choice of colours is one `Bits::select` on words. `pack_scalar` is its one
  scalar restatement (the cell grid's border).
- Four channels as one kernel: shared geometry is emitted once (CLAUDE.md).
- `Frame<P, M = Vec<P>>`: a `width × height` table in any memory `M`, rows
  `pitch ≥ width` apart (`Frame::new` is the dense heap frame, `Frame::from_memory`
  any other). CPU workers claim bands of the height requested by the lattice.
  A band can use one row traversal or several complete tiles. Stores land in
  the frame at `stride = pitch` and leave padding untouched.
- Colour input data (`Color`, `Rgba8`, `Bgra8`); the cell grid as a packed
  program. The view specializes both metrics and extents.

## Never
- Keep device-specific scheduling in the backend. CPU `Packed` and `CellGrid`
  scenes use `render_bands`. Native and WASI [raster transducers](../../../pixelflow-core/src/raster/mod.rs)
  claim disjoint pitched rows. A frame stays borrowed until all loans return. The `metal` feature on macOS adds `Scene::Metal`
  for surface rendering through `RenderTarget`, and WASI adds `Scene::WebGpu`.
- CPU `render_bands` rejects a mismatch between `P::packed_shifts()` and
  the compiled program. Metal surfaces use the platform's BGRA layout.
- Codegen owns SIMD widths and ISA choices. The Metal adapter and tests
  use `pixelflow-codegen` directly.

## Contract
`mod.rs` declares `cell_grid` and `packed` (x86-64, aarch64), `color`, `frame`,
`pixel`, `psychedelic`, `renderer` (own intent), `scene`. `packed`: `PackedManifold`,
`PackedFrame`. `cell_grid`: `CellGridView` specializes on resize and binds snapshots as `CellGridPackedFrame`. `CellGridPackedManifold` supports uniform metrics.
`scene`: `Scene`, `compile_packed_for`, `compile_cell_grid_for`, `constant_scene_for`.

## Enforced by
- Types: `Pixel::packed_shifts` is an `Option`, so `compile_packed_for` refuses
  a format with no packed form; `PackedManifold::compile` asserts the shifts
  permute the four byte lanes.
- Tests: `scene.rs` `mismatched_frame_format_is_refused`,
  `a_pitched_frame_indexes_like_a_dense_one_and_its_padding_is_never_written`;
  `frame.rs` (a short pitch or short memory refused, a pitched frame is no
  dense slice); `color.rs` `packed_shifts_agree_with_pixel_from_rgba`; `tests/rendering_contract.rs`;
  `packed::tests::four_channels_share_one_geometry` (four channels emit under 2x the
  code of one; named in `.github/workflows/rust.yaml`).
- desloppify `simd-is-codegens`, `per-frame-allocation`, `no-terminal-logic-in-pixelflow`.

## Behind
- `packed.rs` imports `pixelflow_ir` (`UniformDecl`, `Bits`,
  `Kernel`), which D16 reserves to compiler crates; no CI job checks it
  (the-language-is-kernel D16; exprarena-on-dag Stage D).
- `color.rs` holds the ANSI palette (`NamedColor`, the 256-colour cube) and
  `AttrFlags`, terminal vocabulary used by `core-term`, against "no terminal
  logic in PixelFlow"; `cell_grid.rs` names the terminal as its production
  caller (D13 moves the grid up).

## Decided in
`docs/archive/plans/2026-09-06-kernel-with-a-lattice.md` (S2, S3b, S4a),
`docs/language/2026-09-25-the-language-is-kernel.md` (D13, D16),
`docs/language/2026-10-15-kernels-evaluate-kernels.md` §2–§3,
`docs/runtime/2026-12-11-zero-copy-presentation.md` §2–§3 (pitch, memory).
