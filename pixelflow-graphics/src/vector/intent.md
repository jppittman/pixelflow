# pixelflow-graphics/src/vector

**Is.** The common [graphics](../../intent.md) interpretation of closed oriented
contours as a scalar field of pixel coverage.

## Owns
- [Outline geometry](outline.rs) stores lines and quadratics, validates contours,
  applies affine placement and offers cubic approximation. For screen-space
  coverage, place controls before [splitting at extrema](monotone.rs).
- [The area fold](loop_blinn.rs) sums signed contributions before applying
  `FillRule` and the endpoint snap. `NonZero` uses saturated absolute winding
  area. `EvenOdd` uses distance to an even integer. Both approximate pixels
  containing multiple regions of different winding.
- [Mapped coverage](loop_blinn/footprint.rs) uses the inverse local Jacobian
  of a differentiable, locally invertible map. It transforms unsplit segments
  before clipping to the filter. `Box` and `Smooth` have different footprints.

## Never
- Keep TrueType decoding in [fonts](../fonts/intent.md), SVG interpretation
  in [SVG](../svg.rs), and material choice and painter order in the caller.
  Never add clamped coverages to recover the winding of a single path.
- A piece that reaches a row can affect winding even when its X interval
  misses the destination. Restrict the row set without losing such pieces.

## Contract
- [Exports](mod.rs) include `OutlineBuilder`, `Contour`, `Segment`, `Affine`,
  `Support`, `coverage_at`, `coverage_with`, `Filter` and `FillRule`.
- `loop_blinn::glyph` and `run` supply a `Glyph`. `kernel_for` chooses a fill
  rule. `paint` guards a colour blend with the glyph’s support.
- [`PathRows::of` and `PathPrograms`](loop_blinn/program.rs) prepare a block and
  cache a compiled program per piece count at a fixed extent. `draw` returns
  coverage. `visit_coverage` visits nonzero samples in scan order, band by band.
  The font-facing aliases are `GlyphRows` and `FontPrograms`.

## Enforced by
[Program tests](loop_blinn/program/tests.rs) compare clipped and reflected
bands with an unbroken tile. [Winding tests](../../tests/loop_blinn_winding.rs),
[footprints](../../tests/glyph_footprint.rs) and [edge cases](../../tests/glyph_area_edge_cases.rs)
check signs, maps and degenerate geometry.

## Behind
As of 2026-12-22 the table fold buckets trip counts while uniform programs
compile on first use. Band visits still allocate local rows and masks.
Compare [glyph reuse](../../examples/glyph_reuse_probe.rs) and full-path
coverage before changing how either representation is selected.

## Decided in
[Vector artwork and text](../../../docs/MASTER_PLAN.md#vector-artwork-and-text) ·
[Maps, forms and Stokes](../../../docs/graphics/2026-12-19-maps-forms-and-stokes.md) ·
[Coverage formula](../../../docs/archive/plans/2026-09-23-a-glyph-is-a-formula.md) ·
[Module map](../../../docs/MODULES.md)
