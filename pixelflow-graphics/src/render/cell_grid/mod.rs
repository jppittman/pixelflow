//! # The cell grid as a packed program
//!
//! [`CellGridShape`] denotes four channel kernels over two
//! bound inputs — cell data and a coverage atlas. This module turns them into a
//! packed frame (`u32` pixels in IR via [`PackedManifold`]) for a given byte
//! order, with the two inputs bound per frame.
//!
//! [`CellGridView`] specializes geometry until resize. For animated geometry,
//! [`CellGridPackedManifold`] accepts a uniform block. Both compile the same
//! channel expressions and select the border outside the covered grid.
//!
//! A coverage atlas can be a [`TileTable`], whose tiles are computed when they
//! are first drawn. [`CellGridPackedFrame::prepare_rows`] computes those its
//! rows sample before it draws them, so every way of drawing a frame does.
//!
//! The terminal's text grid is the production caller; sprite grids and
//! tile-based scenes are the same primitive.

mod grid;
pub use grid::*;

use std::sync::{Arc, Mutex};

use pixelflow_core::lattice::PIXEL_CENTER;
use pixelflow_core::{IndexRange, Kernel, Manifold, TileTable, Uniform, UniformBlock};

use crate::render::Pixel;
use crate::render::color::PlatformPixel;
use crate::render::packed::{PackedFrame, PackedManifold, pack_scalar};
use crate::scene3d::Rgba;

/// Where a grid's cells go, and the color around them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellGridLayout {
    /// The extents. They describe the atlas after all new tiles have been
    /// allocated. A grid of no cells is all border.
    pub shape: CellGridShape,
    /// The size of a cell and of a tile.
    pub metrics: CellGridMetrics,
    /// Linear RGBA of the frame outside the grid.
    pub border: [f32; 4],
}

/// A grid to draw. Making one compiles nothing, and whoever draws it does.
#[derive(Clone)]
pub struct CellGridSource {
    /// All that its program depends on.
    pub layout: CellGridLayout,
    /// Per-cell glyph and color data, row by row.
    pub cells: Arc<Vec<f32>>,
    /// The coverage atlas.
    pub atlas: CellAtlas,
}

/// The current specialization of a grid for the platform frame.
/// Shape and metric changes recompile. Cell, atlas, or border edits only bind a new snapshot.
#[derive(Default)]
pub struct CellGridView(GridView<PlatformPixel>);

/// A cached grid specialization for pixel format P.
#[derive(Default)]
pub(crate) struct GridView<P: Pixel> {
    current: Option<Specialization<P>>,
}

struct Specialization<P: Pixel> {
    shape: CellGridShape,
    metrics: CellGridMetrics,
    grid: [u32; 2],
    packed: PackedManifold<P>,
    tiled: Tiled<P>,
    inputs: CellGridInputs,
    border_slots: [Uniform; 4],
    border_block: UniformBlock,
    border: u32,
}

/// The per-frame snapshot bound without recompiling: cells, coverage atlas, and border colour.
pub struct CellGridSnapshot {
    /// Per-cell glyph and color data, row by row.
    pub cells: Arc<Vec<f32>>,
    /// The coverage atlas.
    pub atlas: CellAtlas,
    /// Linear RGBA painted outside the covered grid.
    pub border: [f32; 4],
}

/// The coverage a grid samples.
#[derive(Clone)]
pub enum CellAtlas {
    /// Row-major texels.
    Texels(Arc<Vec<f32>>),
    /// Tiles, which the frame computes when it first draws them.
    Tiles(Arc<TileTable>),
}

impl From<Arc<Vec<f32>>> for CellAtlas {
    fn from(texels: Arc<Vec<f32>>) -> Self {
        Self::Texels(texels)
    }
}

impl From<Arc<TileTable>> for CellAtlas {
    fn from(tiles: Arc<TileTable>) -> Self {
        Self::Tiles(tiles)
    }
}

/// A program reading the tile table that the last frame did, so that binding
/// the table allocates only when it is another one.
struct Tiled<P: Pixel = PlatformPixel>(Mutex<Option<(Arc<TileTable>, PackedManifold<P>)>>);

impl<P: Pixel> Default for Tiled<P> {
    fn default() -> Self {
        Self(Mutex::new(None))
    }
}

impl<P: Pixel> Tiled<P> {
    /// `frame` of the program that `bind` makes for `table`.
    fn frame(
        &self,
        table: Arc<TileTable>,
        bind: impl FnOnce(Arc<TileTable>) -> PackedManifold<P>,
        frame: impl FnOnce(&PackedManifold<P>) -> PackedFrame<P>,
    ) -> PackedFrame<P> {
        let mut last = self.0.lock().expect("tile binding poisoned");
        let current = last.take().filter(|(at, _)| Arc::ptr_eq(at, &table));
        let (_, program) =
            last.insert(current.unwrap_or_else(|| (Arc::clone(&table), bind(table))));
        frame(program)
    }
}

/// Pixel rows per row of cells.
fn cell_px(metrics: &CellGridMetrics) -> f32 {
    metrics.cell_h * metrics.scale
}

impl CellGridView {
    /// Whether a clean frame still has the geometry and border last submitted.
    #[must_use]
    pub fn matches(
        &self,
        shape: CellGridShape,
        metrics: CellGridMetrics,
        border: [f32; 4],
    ) -> bool {
        let shifts = super::pixel::packed_shifts_of::<PlatformPixel>("CellGridView");
        self.0.current.as_ref().is_some_and(|view| {
            view.shape == shape
                && view.metrics == metrics
                && view.border == pack_scalar(border, shifts)
        })
    }

    /// Bind a snapshot. The shape must describe the atlas after all new tiles
    /// have been allocated. In-flight frames retain their original bindings.
    pub fn frame(
        &mut self,
        shape: CellGridShape,
        metrics: CellGridMetrics,
        snapshot: CellGridSnapshot,
    ) -> CellGridPackedFrame {
        self.0.frame(shape, metrics, snapshot)
    }
}

impl<P: Pixel> GridView<P> {
    pub(crate) fn frame(
        &mut self,
        shape: CellGridShape,
        metrics: CellGridMetrics,
        snapshot: CellGridSnapshot,
    ) -> CellGridPackedFrame<P> {
        let shifts = super::pixel::packed_shifts_of::<P>("CellGridView");
        let packed_border = pack_scalar(snapshot.border, shifts);
        let view = match self.current.as_mut() {
            Some(view) if view.shape == shape && view.metrics == metrics => view,
            _ => {
                let kernels = shape.specialized_channels(metrics);
                let grid = shape.grid_extent(&metrics);
                let border_slots = [(); 4].map(|()| Uniform::new(0.0));
                let border_kernels = border_slots.map(|u| u.kernel());
                let in_grid = shape.specialized_in_grid_mask(&metrics);
                let color =
                    Rgba::from(&kernels.channels).select(&in_grid, &Rgba::from(&border_kernels));
                let extent = [shape.frame_w.max(1), shape.frame_h.max(1)];
                let packed = PackedManifold::<P>::compile(&color, extent);
                let mut border_block = packed.block();
                for (slot, value) in border_slots.iter().zip(snapshot.border) {
                    border_block
                        .set(*slot, value)
                        .expect("border slot declared by CellGridView kernel");
                }
                self.current.insert(Specialization {
                    shape,
                    metrics,
                    packed,
                    tiled: Tiled::default(),
                    inputs: kernels.inputs,
                    border_slots,
                    border_block,
                    border: packed_border,
                    grid,
                })
            }
        };
        if view.border != packed_border {
            view.border = packed_border;
            let mut block = view.packed.block();
            for (slot, value) in view.border_slots.iter().zip(snapshot.border) {
                block
                    .set(*slot, value)
                    .expect("border slot declared by CellGridView kernel");
            }
            view.border_block = block;
        }
        let cells_buf = Arc::clone(&snapshot.cells);
        let cells = view.inputs.cells.snapshot(snapshot.cells);
        let (frame, tiles) = match snapshot.atlas {
            CellAtlas::Texels(texels) => (
                view.packed.frame_with_inputs(
                    &[cells, view.inputs.atlas.snapshot(texels)],
                    &view.border_block,
                ),
                None,
            ),
            CellAtlas::Tiles(table) => {
                let demand = TileDemand {
                    table: Arc::clone(&table),
                    cells: cells_buf,
                    row_width: view.shape.cells_row_width(),
                    cell_px: cell_px(&metrics),
                };
                let frame = view.tiled.frame(
                    table,
                    |table| view.packed.with_tiles(view.inputs.atlas, table),
                    |program| program.frame_with_inputs(&[cells], &view.border_block),
                );
                (frame, Some(demand))
            }
        };
        CellGridPackedFrame {
            frame,
            grid: view.grid,
            tiles,
        }
    }
}

/// A cell grid compiled for one shape and one pixel format `P`.
///
/// Compile once per shape ([`CellGridPackedManifold::compile`]) — only an
/// extent recompiles anything — lay out a metric with
/// [`CellGridPackedManifold::params`], and stamp per-frame data into it with
/// [`CellGridPackedManifold::frame`].
pub struct CellGridPackedManifold<P: Pixel = PlatformPixel> {
    shape: CellGridShape,
    inputs: CellGridInputs,
    slots: CellGridSlots,
    packed: PackedManifold<P>,
    tiled: Tiled<P>,
}

/// One metric, laid out for one packed program: the argument values its
/// kernel reads, and the index range the grid covers at that metric.
///
/// Making one is where a resize's arithmetic happens; a frame that reuses it
/// costs nothing but refcounts, which is what keeps the render path free of
/// per-frame allocation.
pub struct CellGridPackedParams {
    block: UniformBlock,
    grid: [u32; 2],
    cell_px: f32,
}

impl<P: Pixel> CellGridPackedManifold<P> {
    /// Compose and JIT-compile the packed program for `shape` and pixel format `P`,
    /// with `default_bg` (linear RGBA) painted outside the grid.
    ///
    /// # Panics
    ///
    /// Panics on a degenerate shape, if `P` has no packed RGBA form, or if
    /// compilation fails.
    #[must_use]
    pub fn compile(shape: CellGridShape, default_bg: [f32; 4]) -> Self {
        let kernels = shape.channel_kernels();
        let in_grid = shape.in_grid_mask(&kernels.slots);
        let border = default_bg.map(Kernel::constant);
        let color = Rgba::from(&kernels.channels).select(&in_grid, &Rgba::from(&border));
        let packed = PackedManifold::<P>::compile(&color, [shape.frame_w, shape.frame_h]);
        let CellGridKernels { inputs, slots, .. } = kernels;
        Self {
            shape,
            inputs,
            slots,
            packed,
            tiled: Tiled::default(),
        }
    }

    /// Lay `metrics` out for this program: the block its kernel reads, plus
    /// the grid's index range at that metric. **This is the whole of a resize
    /// that keeps the shape** — no arena, no saturation, no compile.
    ///
    /// # Panics
    ///
    /// Panics on a non-positive or non-finite metric.
    #[must_use]
    pub fn params(&self, metrics: &CellGridMetrics) -> CellGridPackedParams {
        let mut block = self.packed.block();
        self.slots
            .write(&mut block, metrics)
            .expect("the slots were minted with this program's kernels");
        CellGridPackedParams {
            block,
            grid: self.shape.grid_extent(metrics),
            cell_px: cell_px(metrics),
        }
    }

    /// Bind one frame's data. `cells` is `CELL_STRIDE` `f32`s per cell,
    /// row-major; `atlas` is the coverage atlas, row-major texels or a
    /// [`TileTable`]. Both are `Arc`s so a frame in flight keeps its data
    /// alive while the caller prepares the next one.
    ///
    /// `params` holds the metrics, which have no value of their own, and goes
    /// through [`PackedManifold::frame_with`]: the plain `bind` refuses a
    /// program that has arguments.
    ///
    /// # Panics
    ///
    /// Panics if either buffer's length does not match the shape, or if
    /// `params` was laid out for a different program.
    #[must_use]
    pub fn frame(
        &self,
        params: &CellGridPackedParams,
        cells: Arc<Vec<f32>>,
        atlas: impl Into<CellAtlas>,
    ) -> CellGridPackedFrame<P> {
        let cells_buf = Arc::clone(&cells);
        let cells = self.inputs.cells.snapshot(cells);
        let (frame, tiles) = match atlas.into() {
            CellAtlas::Texels(texels) => (
                self.packed
                    .frame_with_inputs(&[cells, self.inputs.atlas.snapshot(texels)], &params.block),
                None,
            ),
            CellAtlas::Tiles(table) => {
                let demand = TileDemand {
                    table: Arc::clone(&table),
                    cells: cells_buf,
                    row_width: self.shape.cells_row_width(),
                    cell_px: params.cell_px,
                };
                let frame = self.tiled.frame(
                    table,
                    |table| self.packed.with_tiles(self.inputs.atlas, table),
                    |program| program.frame_with_inputs(&[cells], &params.block),
                );
                (frame, Some(demand))
            }
        };
        CellGridPackedFrame {
            frame,
            grid: params.grid,
            tiles,
        }
    }
}

/// On-demand atlas tile computation for a row band of a cell-grid frame.
#[derive(Clone)]
pub(crate) struct TileDemand {
    table: Arc<TileTable>,
    cells: Arc<Vec<f32>>,
    row_width: u32,
    cell_px: f32,
}

impl TileDemand {
    pub(crate) fn missing(&self, rows: usize, out: &mut Vec<(f32, f32)>) {
        self.table.missing(self.origins(0, rows), out);
    }

    pub(crate) fn fill_tile(&self, origin: (f32, f32)) {
        self.table.fill(std::iter::once(origin));
    }

    pub(crate) fn fill(&self, y0: usize, rows: usize) {
        self.table.fill(self.origins(y0, rows));
    }

    fn origins(&self, y0: usize, rows: usize) -> impl Iterator<Item = (f32, f32)> + Clone {
        // The kernel's own rounding can move a sample this close to a boundary,
        // relative to its position, into the cell on the other side.
        const ROUNDING: f32 = 8.0 * f32::EPSILON;
        let row_width = self.row_width as usize;
        let cell = |row: usize| (row as f32 + PIXEL_CENTER) / self.cell_px;
        let first = (cell(y0) * (1.0 - ROUNDING)) as usize;
        let last = (cell((y0 + rows).saturating_sub(1)) * (1.0 + ROUNDING)) as usize;
        let start = first.saturating_mul(row_width).min(self.cells.len());
        let end = self.cells.len().min((last + 1) * row_width);
        let end = if rows == 0 { start } else { end };
        let (cells, _) = self.cells[start..end].as_chunks::<CELL_STRIDE>();
        cells.iter().map(|cell| (cell[0], cell[1]))
    }
}

/// One frame of a packed cell grid: the compiled program with its memory and
/// metric bound, and the index range the grid covers. Cheap to clone.
pub struct CellGridPackedFrame<P: Pixel = PlatformPixel> {
    frame: PackedFrame<P>,
    /// The grid's device-pixel extent.
    grid: [u32; 2],
    /// Present when the atlas is a lazy [`TileTable`].
    tiles: Option<TileDemand>,
}

impl<P: Pixel> Clone for CellGridPackedFrame<P> {
    fn clone(&self) -> Self {
        Self {
            frame: self.frame.clone(),
            grid: self.grid,
            tiles: self.tiles.clone(),
        }
    }
}

impl<P: Pixel> CellGridPackedFrame<P> {
    pub(crate) fn into_parts(self) -> (PackedFrame<P>, Option<TileDemand>) {
        (self.frame, self.tiles)
    }

    /// The bound packed pixel program.
    #[must_use]
    pub fn manifold(&self) -> &Manifold {
        self.frame.manifold()
    }

    /// The bound packed pixel program shifted to start at row `y0`.
    #[must_use]
    pub fn manifold_at(&self, y0: usize) -> Manifold {
        self.frame.manifold_at(y0)
    }

    /// The frame indices the grid covers.
    #[must_use]
    pub fn grid_range(&self) -> IndexRange {
        IndexRange::new(0, 0, self.grid[0] as usize, self.grid[1] as usize)
    }

    /// Compute any atlas tiles sampled by pixel rows `y0..y0 + rows` before collapsing.
    pub fn prepare_rows(&self, y0: usize, rows: usize) {
        if let Some(tiles) = &self.tiles {
            tiles.fill(y0, rows);
        }
    }
}
