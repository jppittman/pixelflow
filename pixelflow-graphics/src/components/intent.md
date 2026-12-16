# pixelflow-graphics/src/components

**Is.** The graphics crate’s target-dependent public exports.

## Owns
Native fonts, lighting, scene construction, menus and SDF module selection.

## Never
Keep the native compiler out of the WASI dependency graph.

## Contract
Frame is shared. The native build also exports glyph and font types.

## Enforced by
Native graphics tests and the Foldlight WASI build.

## Behind
Browser applications load precompiled scenes.

## Decided in
[PixelFlow architecture](../../../docs/MASTER_PLAN.md).
