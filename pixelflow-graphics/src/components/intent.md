# pixelflow-graphics/src/components

**Is.** The private module that assembles the author-facing exports of
[PixelFlow Graphics](../../intent.md) for both native and WASI consumers.

## Owns
- [Module declarations](mod.rs) map source files in the parent directory onto
  the public names imported by the [crate root](../lib.rs).
- The `svg` feature adds [SVG interpretation](../svg.rs). [Cargo features](../../Cargo.toml)
  supply its parser. [Fonts](../fonts/intent.md) separately gate host file
  loading on Unix and Windows.

## Never
- Keep each implementation in its owning module. In particular, graphics
  callers should not need to know its private `components` path.
- Scene placement belongs to [render](../render/intent.md) and the
  [lattice backend](../../../pixelflow-core/src/lattice/backend/intent.md).
  A browser export here does not select WebGPU.

## Contract
- `pub use components::*` exposes [coordinate maps](../coord.rs), [colour literals](../colors.rs),
  [space](../space.rs), [unit fields](../unit.rs), [noise](../noise.rs), [warps](../warp.rs),
  [lighting](../lighting.rs), [SDF](../sdf.rs), [scene3d](../scene3d.rs),
  [vector](../vector/intent.md), [fonts](../fonts/intent.md) and [UI](../ui/intent.md).
- `Font`, `CachedGlyph`, `CachedText`, `GlyphCache` and `Frame` also have short
  root imports. The root declares `render` and its colour exports separately.

## Enforced by
[Literal tests](../../tests/field_literals.rs) and [menu tests](../../tests/menu.rs)
compile against public names. [Foldlight on WASI](../../../pixelflow-runtime/examples/foldlight/web/intent.md)
builds the same scene fields and selects a lattice at the demand site.

## Behind
As of 2026-12-22 the path declarations and the root export list split API
ownership across two files. Check both when moving a module, especially
feature-gated exports that a default build will not exercise.

## Decided in
[Scene composition](../../README.md#compose-a-scene) ·
[Maps and forms](../../../docs/graphics/2026-12-19-maps-forms-and-stokes.md) ·
[Module map](../../../docs/MODULES.md)
