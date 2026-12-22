# pixelflow-graphics/src/fonts

**Is.** The [graphics](../../intent.md) adapter from TrueType outlines and text
placement to [vector coverage](../vector/intent.md) and reusable coverage tables.

## Owns
- [TrueType](ttf.rs) reads cmap, glyf, loca, horizontal metrics and kerning.
  It resolves component placement, implied points, em scale and screen
  orientation on control points before coverage is compiled.
- [`text`](text.rs) places outlines by advances. A run sums signed areas in
  one frame before the nonzero fill rule clamps the result. A scale changes
  the pixel footprint, so apply it to geometry before the coverage fold.
- [`GlyphCache`](cache.rs) bakes individual tiles on demand. The size bucket
  rounds up in fours with minimum eight. Density rounds to eighths.
  `CachedGlyph::kernel` reads bilinearly. `CachedText` positions cached tiles.
- [`GlyphAtlas`](atlas.rs) gives one font and size a shared coverage buffer.
  `uv` bakes a new tile at pixel centres or returns the reserved blank for an
  unavailable glyph. `buffer` shares a snapshot. Growth preserves earlier
  slot origins and increments `epoch`. [The terminal](../../../core-term/src/terminal_app.rs)
  binds atlas and cell snapshots together.

## Never
- Leave monotone splitting, area and winding to [vector](../vector/loop_blinn.rs).
  Keep colour packing, terminal state and native instruction selection outside.
- Treat each cache as specific to a font. A codepoint alone cannot identify
  an outline across faces. A table snapshot must remain valid after growth.

## Contract
[Exports](mod.rs) include `Font`, `text`, `GlyphCache`, `CachedGlyph`, `CachedText`,
`GlyphAtlas` and the shared outline, `Glyph`, `Support`, `GlyphRows` and `FontPrograms`
types. [Unix and Windows loaders](loader.rs) own bytes and lend parsed views.
[UI labels](../ui/caption.rs) bake a whole run with a transparent border.
[Grid rendering](../render/cell_grid.rs) consumes reusable coverage and UVs.

## Enforced by
[Run tests](../../tests/run_is_a_glyph.rs) exercise the common signed sum.
[Area checks](../../tests/glyph_exact_area.rs), [FreeType](../../tests/freetype_oracle.rs)
and [atlas goldens](../../tests/glyph_atlas_golden.rs) cover distinct references.
[Cache tests](cache.rs) distinguish density from size. [Atlas tests](atlas.rs)
check missing glyphs, repeated lookups and growth.

## Behind
As of 2026-12-22 `GlyphCache::get` accepts a font but its key lacks face identity.
The run and cached-text paths also differ on kerning and missing glyphs.
Compare these semantics before substituting one for the other. Per-count
[programs](../vector/loop_blinn/program.rs) coexist with both caches.

## Decided in
[A run is a glyph](../../../docs/archive/plans/2026-09-09-a-run-is-a-glyph.md) ·
[Coverage formula](../../../docs/archive/plans/2026-09-23-a-glyph-is-a-formula.md) ·
[Language decision D10](../../../docs/language/2026-09-25-the-language-is-kernel.md) ·
[Module map](../../../docs/MODULES.md)
