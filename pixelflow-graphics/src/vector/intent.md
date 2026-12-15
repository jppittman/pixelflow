# pixelflow-graphics/src/vector

**Is.** A field giving the area of an oriented outline inside each pixel.

## Owns
- Geometry, affine placement, splitting at extrema and analytic coverage.
- PathPrograms caches a uniform program per piece count at a fixed extent.
- Space in the graphics crate supplies forward and inverse joint transforms.

## Never
- No font parsing or paint ordering. Each path contributes signed areas.
  Clamp only after the entire sum, including all contours and holes.

## Contract
`outline.rs` defines closed contours. `monotone.rs` splits them after
placement. `loop_blinn.rs` builds a kernel or a reusable program. A band
includes every piece that reaches its rows, even outside its x range.
The experimental coverage_at derives a pixel footprint from a locally
invertible coordinate map. A nonlinear map uses its local tangent.

## Enforced by
- bands_match_an_unbroken_tile_across_clipped_and_reflected_curves checks band visits.
- The glyph footprint integration test compares against independent area oracles.

## Behind
- Band visits allocate temporary rows and masks.

## Decided in
- [Master plan](../../../docs/MASTER_PLAN.md)
