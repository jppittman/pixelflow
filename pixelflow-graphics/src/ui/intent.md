# pixelflow-graphics/src/ui

**Is.** A menu surface at a point gives premultiplied color and a reply.
An occurrence and an interaction snapshot determine the next snapshot and
an optional action.

## Owns
- `mod.rs` pairs a color with a record, places both and composes layers.
- `catalog.rs` enumerates the visible alternatives and pairs discrete controls
  with application values. Browsing only moves a cursor. An application owns
  its items, buying rules and persistence.
- `layout.rs` folds centered cells into placements and whole-surface choices.
- `paint.rs` supplies feedback, captions and HUD materials.
- `input.rs` compiles pointer batches and defines the pure interaction step.

## Never
- No widget tree, hit rectangles, scalar sampling API, event callbacks or
  application commands. The spatial work uses existing kernel operations.
- No dependency on platform events or a window system.

## Contract
`at` transforms the picture, reply and any captured value field together.
`select` chooses a whole surface. `over` blends ink and takes the first
non-passing reply. A clip affects initial ownership. An acquired slider
continues along its placed local value field beyond the clip.
The flat control list defines keyboard order and unambiguous identities.
The application owns the state, device identities and any action mapping.

## Enforced by
[Catalog tests](../../tests/catalog.rs), [menu tests](../../tests/menu.rs) and the [example](../../examples/menu.rs).

## Behind
The color uses the ordinary packed renderer. The input projection uses CPU
record collapse over a lattice of active pointers. Native builds export this
module through the graphics components module.

## Decided in
[PixelFlow architecture](../../../docs/MASTER_PLAN.md) and
[Every material has an origin](../../../docs/graphics/2026-12-15-every-material-has-an-origin.md).
