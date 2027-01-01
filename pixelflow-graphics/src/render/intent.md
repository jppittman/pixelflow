# pixelflow-graphics/src/render

**Is.** The [graphics](../../intent.md) boundary from a colour field to a scene
whose argument snapshot can be rendered into a particular frame.

## Owns
- [Pixel](pixel.rs) specifies byte positions. [Colour](color.rs) supplies
  `Rgba8`, `Bgra8`, `PlatformPixel` and input colours. [Packing](packed.rs)
  uses [ColorCube](../colors.rs) to scale by 255, clamp, truncate, shift and
  combine channels. A whole-colour choice selects one packed word.
- [Frame<P, M>](frame.rs) stores logical width and height in memory with
  `pitch >= width`. [Scene](scene.rs) checks the format and hands disjoint
  CPU claims to the [persistent team](../../../pixelflow/src/raster/intent.md).
  The logical columns are writable. Padding must survive.

## Never
- Do not emit shader code here. [Lattice adapters](../../../pixelflow/src/lattice/backend/intent.md)
  place a field. [Codegen](../../../pixelflow/src/codegen/intent.md) prepares the
  compute program. The [runtime platform](../../../pixelflow-runtime/src/platform/intent.md)
  owns the drawable, event loop and presentation.
- Never draw a GPU submission into ordinary CPU memory. A surface target
  must hold the program lock through binding and use of the queued values.

## Contract
- [Exports](mod.rs) include `Frame`, `Pixel` and core’s `raster`. [Scene](scene.rs)
  exposes `Scene`, `RenderTarget`, `compile_packed_for`, `compile_platform_packed`,
  `constant_scene_for`, `constant_platform_scene`, `compile_cell_grid_for` and
  `compile_platform_cell_grid`. [Manifold](../../../pixelflow/src/lattice/manifold.rs)
  snapshots the scalar and table arguments of a CPU kernel.
- `compile_packed_for<P>` prepares general CPU rows and an optional tile,
  consulting the [tile cache](../../../pixelflow/src/codegen/jit_cache.rs).
- [CellGridView](cell_grid/intent.md)
  specializes geometry and binds changing [atlas](../fonts/intent.md) and cell
  snapshots. `CellGridPackedManifold` also supports uniform metrics.
- [The renderer](renderer/intent.md) delegates to `RenderTarget::render_scene`.
  CPU bands consume `Packed` and `CellGrid` frames. Surface adapters also accept
  `Metal` and `WebGpu`.

## Enforced by
[Scene tests](scene.rs) reject crossed formats and check padding and parallel
agreement. [Packing tests](packed.rs) cover exact guards, shared geometry and
word selection. [Contract tests](../../tests/rendering_contract.rs) and
[goldens](../../tests/common/intent.md) check consumer-visible output.

## Behind
As of 2026-12-22 the Metal and WebGPU adapters repeat scene preparation and
snapshot logic. WebGPU spells out RGBA shifts. The scalar border pack repeats
channel quantization. ANSI attributes and direct IR imports remain here.

## Decided in
[Presentation and pitch](../../../docs/runtime/2026-12-11-zero-copy-presentation.md) ·
[Repeated scenes](../../../docs/MASTER_PLAN.md#automatic-materialization-in-repeated-scenes) ·
[Language boundaries](../../../docs/language/2026-09-25-the-language-is-kernel.md) ·
[Module map](../../../docs/MODULES.md)
