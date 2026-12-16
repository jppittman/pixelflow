# Vector coverage

**Is.** An outline is a collection of closed oriented contours in a common coordinate
frame. Its coverage is the absolute sum of signed pixel areas, saturated at
one with the existing endpoint snap. A line or quadratic contributes through
its monotone pieces. Application layers own paint, order and source formats.

## Owns
- `outline` owns the geometry and affine placement.
- `monotone` splits at extrema after placement.
- `loop_blinn` owns the coverage kernel and the experimental derivative-based
  `coverage_at` for invertible coordinate maps.

## Never
- Do not interpret fonts or choose paints here. The font adapter owns TrueType
  interpretation. The wardrobe example supplies contours and ordered materials.

## Contract
- `PathPrograms` caches one uniform program per piece count at a fixed extent.
  `visit_coverage` restricts the signed sum to horizontal bands. All pieces
  reaching a row contribute to winding even if their x range misses the tile.
  The sum is clamped once per path. Different paints stay separate.

## Enforced by
`bands_match_an_unbroken_tile_across_clipped_and_reflected_curves` compares
bands with full coverage. The graphics integration tests compare both font
paths against independent area oracles.

## Behind
Programs compile on first use and
band visits currently allocate temporary rows and masks.

## Decided in
`docs/MASTER_PLAN.md`, `docs/archive/plans/2026-09-23-a-glyph-is-a-formula.md`.
