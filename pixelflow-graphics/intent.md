# pixelflow-graphics

**Is.** PixelFlow Graphics owns the [scene conventions](README.md#compose-a-scene).
A color field is a tree of whole-color choices with four normalized channels
per leaf. The library supplies literal conversions and packing. The compiler
works with field operations and words. [Vector paths](src/vector/intent.md) describe
signed-area coverage and [render](src/render/intent.md) describes frame output.

## Owns
- Byte order: `Pixel::packed_shifts` is the one statement of which byte holds
  which channel; `PlatformPixel` is the platform's choice.
- The pack (`×255`, clamp, shift, or) as IR over four channels
  (`render/packed.rs`): a choice between colours is one select on words.
- Colour as input data (`Color`) and the buffer `Frame<P>`; glyph coverage
  (`fonts/`); analytic 3-D scenes as `Kernel`s, no march (`scene3d.rs`).
- [SDFs](src/sdf.rs) propagate conservative support at scene construction.
  [Lighting](src/lighting.rs) evaluates diffuse spherical harmonics and
  queries the same composed contour for contact and directional visibility.
- [Menus](src/ui/) compose paint and input in shared local coordinates.
  The application supplies pointer batches, keyboard events and state.
- [Scene compilation](src/render/scene.rs) binds a pixel format and backend.
  CPU workers write directly into row bands. The macOS runtime supplies
  a BGRA surface for Metal scenes.

## Never
- No terminal logic: Cargo.toml names neither `core-term` nor
  `pixelflow-runtime`; no PTY, escape-sequence or scrollback item is in `src/`.
- Codegen owns ISA-specific emission and SIMD widths. The optional Metal
  backend and tests depend on `pixelflow-codegen`.
- `Scene::render` accepts the CPU variants `Packed` and `CellGrid`.
  `Scene::Metal` requires a surface-capable `RenderTarget`.
- No caller chooses a byte order: `compile_packed_for::<P>` reads it from `P`,
  and `render` asserts the frame's `P` packs the shifts the kernel compiled for.

## Contract
`src/components/mod.rs` declares `colors`, `space`, `vector`, `fonts`, `lighting`, `render`, `scene3d`, `ui`, `sdf` and re-exports `Font`, `GlyphCache`,
`CachedGlyph`, `CachedText`, `Color`, `NamedColor`, `AttrFlags`, `Pixel`, `Rgba8`,
`Bgra8`, `PlatformPixel`, `Frame`. `render::scene` exposes `SceneLattice`, `SceneProgram`, `RenderTarget`, `Scene`, `compile_packed_for`,
`compile_cell_grid_for`, `constant_scene_for`. `scene3d`: `Rgba`, `Ray`, `Hit`,
`Sphere`, `Plane`, `sky`, `checker`.

## Enforced by
- Cargo: `core-term` and `pixelflow-runtime` depend on it; a dependency back is a cycle.
- desloppify `no-terminal-logic-in-pixelflow`, `simd-is-codegens` and
  `per-frame-allocation`, each covering `pixelflow-graphics/**`.
- `render::color::tests::packed_shifts_agree_with_pixel_from_rgba`;
  `tests/rendering_contract.rs`; `tests/scene3d_test.rs` and
  `render::packed::tests::four_channels_share_one_geometry` (CI-named in
  `.github/workflows/rust.yaml`); `tests/freetype_oracle.rs`.

## Behind
- Depends on `pixelflow-ir` directly, which D16 forbids: `vector/loop_blinn.rs`
  builds `ExprArena`, `render/packed.rs` names `UniformDecl`; no CI job checks
  D16 (exprarena-on-dag Stage D).
- `GlyphAtlas`, `GlyphCache`, `CachedGlyph` and
  `CachedText` are live; D10 deletes them after C2 measures (the-language-is-kernel, O4).
- Terminal vocabulary lives here (ANSI palette, `AttrFlags`, `render/cell_grid.rs`); D13 moves only core's half.
- CPU rendering spawns workers per call when parallelism is requested.
  The compiled lattice supplies the preferred band height.

## Decided in
`docs/archive/plans/2026-09-06-kernel-with-a-lattice.md` (S3b, S4a), `docs/language/2026-09-25-the-language-is-kernel.md`
(D10, D13, D16), `docs/language/2026-10-15-kernels-evaluate-kernels.md` §2–§3.
