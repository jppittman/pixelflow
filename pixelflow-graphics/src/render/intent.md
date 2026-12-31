# pixelflow-graphics/src/render

**Is.** The [graphics](../../intent.md) boundary from a colour field to a scene
whose argument snapshot can be rendered into a particular frame.

## Owns
- [SceneSchedule](contract.rs) selects a linked viewport and binds snapshots
  in declaration order. Applications can require linked scenes at startup to
  reject source scene and picker compilation across worker threads.
- [CpuScene and SceneLibrary](contract/archive.rs) freeze selected variants
  and restore the same [binding contract](contract.rs). An [adaptive
  build](contract/archive/resize.rs) supplies a continuous field with a
  stated coordinate map for other extents. A fixed-only archive rejects
  unprepared sizes. A different scene or set of immutable captures needs
  its own family. A new plan never mutates one already in flight.
- [Pixel](pixel.rs) specifies byte positions. [Colour](color.rs) supplies
  `Rgba8`, `Bgra8`, `PlatformPixel` and input colours. [Packing](packed.rs)
  uses [ColorCube](../colors.rs) to scale by 255, clamp, truncate, shift and
  combine channels. A whole-colour choice selects one packed word.
- [Frame<P, M>](frame.rs) stores logical width and height in memory with
  `pitch >= width`. [Scene](scene.rs) checks the format and hands disjoint
  CPU claims to the [persistent team](../../../pixelflow-core/src/raster/intent.md).
  The logical columns are writable. Padding must survive.
- [Schedule](packed.rs) obtains producer plans from [core](../../../pixelflow-core/src/lattice/materialize.rs).
  It consumes one [joint cache selection](../../../pixelflow-search/src/egraph/extract/storage.rs)
  per root and prepares a general program and optionally one guarded program. Selection
  happens once at bind time. A specialized argument is omitted only on an
  exact bit match. Check open arguments across the program and its planes.

## Never
- Do not emit shader code here. [Lattice adapters](../../../pixelflow-core/src/lattice/backend/intent.md)
  place a field. [Codegen](../../../pixelflow-codegen/src/intent.md) prepares the
  compute program. The [runtime platform](../../../pixelflow-runtime/src/platform/intent.md)
  owns the drawable, event loop and presentation.
- Never draw a GPU submission into ordinary CPU memory. A surface target
  must hold the program lock through binding and use of the queued values.

## Contract
- [Exports](mod.rs) include `Frame`, `Pixel` and core’s `raster`. [Scene contracts](contract.rs)
  expose `SceneLattice::compile_scene` and `SceneProgram::bind` via `scene`.
  `compile_scene_with` accepts an explicit reconstruction policy.
  `SceneProgram` erases the backend for scalar bindings. A `CpuScene` can
  also accept open tables via `bind_with_inputs`. A scene is one submission
  with its pixel layout, coverage and device lifetime. [Manifold](../../../pixelflow-core/src/lattice/manifold.rs)
  already snapshots the scalar and table arguments of a CPU kernel.
- `compile_packed_for<P>` prepares general CPU rows and an optional tile.
  Repeated CPU scenes instead prepare the [worker shapes](../../../pixelflow-core/src/lattice/manifold.rs)
  they submit. Both consult the same [tile cache](../../../pixelflow-codegen/src/jit_cache.rs).
- [CellGridView](cell_grid.rs)
  specializes geometry and binds changing [atlas](../fonts/intent.md) and cell
  snapshots. `CellGridPackedManifold` also supports uniform metrics.
- [The renderer](renderer/intent.md) delegates to `RenderTarget::render_scene`.
  A [linked surface](contract/archive/surface/intent.md) can present a
  `Packed` frame directly. CPU bands consume the same frame for memory or
  fallback. `CellGrid` uses CPU bands. Surface adapters also accept `Metal`
  and `WebGpu`.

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
