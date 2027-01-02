# pixelflow-graphics

**Is.** The library that expresses artwork as fields of position and delivers
a compiled scene to a destination with a known pixel layout.

## Owns
- [`Rgba`](src/colors.rs) describes four normalized channels or a choice of
  whole colours. `mix` blends channels by coverage. `select` lets the packer
  choose a complete word once. [Scene composition](README.md#compose-a-scene)
  explains how to keep painter order and avoid multiplying choices.
- [Coordinate maps](src/coord.rs), [unit fields](src/unit.rs), [SDFs](src/sdf.rs)
  and [lighting](src/lighting.rs) describe geometry and conservative support.
  Use [bounded shader entries](../docs/language/2026-12-22-the-program-states-its-requirement.md#5-bounded-shader-entries)
  when a consumer can specify the precision it needs. Coverage tests
  check the scalar bound and both byte orders.
  [Foldlight](../pixelflow-runtime/examples/foldlight/art.rs) uses one contour
  for materials and visibility. [Chrome Sphere](../pixelflow-runtime/examples/chrome_sphere.rs)
  composes [analytic intersections](src/scene3d.rs), reflections and a filtered checkerboard.
- [Fonts](src/fonts/intent.md) and optional [SVG](src/svg.rs) supply artwork to
  [vector coverage](src/vector/intent.md). [UI](src/ui/intent.md) pairs a picture
  with replies in the same local coordinates.
- [Render](src/render/intent.md) packs colours, prepares scenes, binds changing
  inputs and lends frames to its [renderer](src/render/renderer/intent.md).

## Never
- Keep OS events, drawable acquisition, presentation and terminal state out of
  art. [Runtime](../pixelflow-runtime/intent.md) owns the platform.
- Bind the field at a [lattice](../pixelflow/src/lattice/intent.md).
  [Codegen](../pixelflow/src/codegen/intent.md) owns ISA and shader lowering.
  A scene should express the same artwork on every target.
- Read the destination order from `Pixel::packed_shifts`. A word prepared for
  one order cannot be stored as another.

## Contract
[The crate root](src/lib.rs) re-exports [components](src/components/intent.md),
`Frame`, `Font`, `Color`, `Pixel` and concrete layouts.
`SceneLattice::compile_scene` prepares repeated draws. `SceneProgram` binds
each frame. CPU scenes draw disjoint row bands through the [renderer](src/render/renderer/intent.md).
Metal and WebGPU scenes require compatible surface targets.

## Enforced by
[Rendering](tests/rendering_contract.rs), [pixel layout](tests/pixel_contract.rs),
[FreeType](tests/freetype_oracle.rs)
and [golden-image checks](tests/common/intent.md) cover different boundaries.
The [manifest](Cargo.toml) has no dependency on a window runtime or terminal.
`scripts/check-pixelflow-exports.sh` guards the crate root against new leaks
(tracking `AttrFlags` in
[pixelflow_exports_exceptions.txt](../scripts/pixelflow_exports_exceptions.txt),
which only shrinks).

## Behind
As of 2026-12-22 [packing](src/render/packed.rs) and [vector formulas](src/vector/loop_blinn.rs)
still depend directly on IR. ANSI attributes and cell geometry also remain in
graphics. The reusable atlas coexists with path programs.

## Decided in
[Language decisions D10, D13 and D16](../docs/language/2026-09-25-the-language-is-kernel.md) ·
[Material coordinates](../docs/graphics/2026-12-15-every-material-has-an-origin.md) ·
[Artwork and text](../docs/MASTER_PLAN.md#vector-artwork-and-text) ·
[Module map](../docs/MODULES.md)
