# pixelflow-graphics/src/render/cell_grid

**Is.** The [render](../intent.md) tile-grid layer: cell-grid geometry, metrics,
per-channel programs, and packed frame views over cell and coverage-atlas tables.

## Owns
- [Grid geometry and channels](grid.rs) (`CellGridShape`, `CellGridMetrics`,
  `GridCell`, `CellGridProgram`, `CellGridFrame`): projects device
  coordinates into cells and atlas texels, blends foreground over background by
  coverage, and keeps per-metric changes as uniform writes.
- [Packed views](mod.rs) (`CellGridView`, `CellGridPackedManifold`,
  `CellGridPackedFrame`, `CellAtlas`, `CellGridSnapshot`): packs the four channels
  with an in-grid border selection into a single `u32` pixel kernel and caches
  specialized views across frames.

## Never
- Do not pull compiler or terminal internals here. This module consumes only the
  public `pixelflow-core` vocabulary (`Kernel`, `Uniform`, `DiscreteParam`,
  `Manifold`, `TileTable`, `Lattice`).
- Do not hardcode a pixel byte order; take packing shifts from `Pixel`.

## Contract
- `CellGridView::frame` specializes on shape and metrics and binds changing cell
  and atlas tables without per-frame allocation.
- `CellGridPackedManifold` compiles once per shape and rebinds metrics via
  uniforms without recompiling.
- `CellGridPackedFrame::prepare_rows` computes missing atlas tiles for the
  requested row band before collapsing that band.

## Enforced by
- [Grid unit tests](grid.rs) check coverage blending, apron clamping, contramap
  DPI scaling, border-range parity, and metric validation.
- [Packed parity tests](../../../tests/cell_grid_gather_parity.rs) and
  [on-demand tile tests](../../../tests/tiles_fill_on_demand.rs) verify parity
  across widths/formats and zero steady-state allocations.

## Behind
- `CellGridPackedFrame` still wraps `PackedFrame` as a distinct `Scene::CellGrid`
  variant solely for `prepare_rows` and `band_rows`.

## Decided in
[Language boundaries](../../../../docs/language/2026-09-25-the-language-is-kernel.md) ·
[Render](../intent.md) ·
[Module map](../../../../docs/MODULES.md)
