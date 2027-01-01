# pixelflow-graphics/src/fonts

**Is.** The [graphics](../../intent.md) adapter from TrueType outlines and text
placement to [vector coverage](../vector/intent.md) and reusable coverage tables.

## Owns
- [FALLBACK_MONO](mod.rs) provides the bundled monospaced face as bytes.
- [TrueType](ttf.rs) reads cmap, glyf, loca, horizontal metrics and kerning.
  It resolves component placement, implied points, em scale and screen
  orientation on control points before coverage is compiled.
- [`text`](text.rs) places outlines by advances. A run sums signed areas in
  one frame before the nonzero fill rule clamps the result. A scale changes
  the pixel footprint, so apply it to geometry before the coverage fold.
- [`GlyphAtlas`](atlas.rs) gives one font and size a shared [tile table](../../../pixelflow/src/lattice/manifold/cache/table.rs).
  `uv` assigns a tile and records its outline, or returns the reserved blank
  for an unavailable glyph. It samples nothing. The [frame](../render/cell_grid/mod.rs)
  that draws a tile computes it. `warm` computes tiles on the calling thread.
  Growth preserves earlier slot origins and increments `epoch`.
  [The terminal](../../../core-term/src/terminal_app.rs) binds the table and
  its cell snapshot together.

## Never
- Leave monotone splitting, area and winding to [vector](../vector/loop_blinn.rs).
  Keep colour packing, terminal state and native instruction selection outside.
- Treat each atlas as specific to a font. A codepoint alone cannot identify
  an outline across faces. A frame's table must remain valid after growth.

## Contract
[Exports](mod.rs) include `Font`, `text`, `GlyphAtlas` and the shared outline,
`Glyph` and `Support` types.
[Unix and Windows loaders](loader.rs) own bytes and lend parsed views.
[UI labels](../ui/caption.rs) bake a whole run with a transparent border.
[Grid rendering](../render/cell_grid/intent.md) consumes reusable coverage and UVs.

## Enforced by
[Run tests](../../tests/run_is_a_glyph.rs) exercise the common signed sum.
[Area checks](../../tests/glyph_exact_area.rs), [FreeType](../../tests/freetype_oracle.rs)
and [atlas goldens](../../tests/glyph_atlas_golden.rs) cover distinct references.
[Atlas tests](atlas.rs) check missing glyphs, repeated lookups and growth.
[Tile tests](../../tests/tiles_fill_on_demand.rs) compare cold frames with
baked ones across threads, new glyphs and growth.

## Behind
None.

## Decided in
[A run is a glyph](../../../docs/archive/plans/2026-09-09-a-run-is-a-glyph.md) ·
[Coverage formula](../../../docs/archive/plans/2026-09-23-a-glyph-is-a-formula.md) ·
[Language decision D10](../../../docs/language/2026-09-25-the-language-is-kernel.md) ·
[Module map](../../../docs/MODULES.md)
