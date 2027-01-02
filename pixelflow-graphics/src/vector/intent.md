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
- [Shared formulas](loop_blinn/formula.rs) keep `ROOT_FLOOR`, `monotone_root`,
  and clamped box-area math in one `kernel!` block shared by `loop_blinn::run`
  and `footprint::coverage_with`.

## Enforced by
[Winding tests](../../tests/loop_blinn_winding.rs),
[footprints](../../tests/glyph_footprint.rs) and [edge cases](../../tests/glyph_area_edge_cases.rs)
check signs, maps and degenerate geometry.

## Behind
None. As of 2027-01-01 the glyph fold uses a `ScheduleParam` upper bound
(`Kernel::over_schedule`, binding stage `Schedule`) over one shared
piece-table capacity, so all font glyphs share one compiled program
(`GlyphProgram` / `loop_blinn::glyph`) without bucketed trip counts or
padding rows.

## Decided in
[Vector artwork and text](../../../docs/MASTER_PLAN.md#vector-artwork-and-text) ·
[Maps, forms and Stokes](../../../docs/graphics/2026-12-19-maps-forms-and-stokes.md) ·
[Coverage formula](../../../docs/archive/plans/2026-09-23-a-glyph-is-a-formula.md) ·
[Module map](../../../docs/MODULES.md)
