//! # The cell grid as a packed program
//!
//! [`pixelflow_core::CellGridShape`] denotes four channel kernels over two
//! bound inputs — cell data and a coverage atlas — and knows nothing about
//! bytes or pixel formats. This is the instance that turns them into a frame:
//! the four channels packed to one `u32` pixel in IR ([`PackedManifold`]) for a
//! given byte order, with the two inputs bound per frame.
//!
//! [`CellGridView`] specializes geometry until resize. For animated geometry,
//! [`CellGridPackedManifold`] accepts a uniform block. Both compile the same
//! channel expressions and paint the complement of the covered index range.
//!
//! A coverage atlas can be a [`TileTable`], whose tiles are computed when they
//! are first drawn. [`CellGridPackedFrame::collapse_rows`] computes those its
//! rows sample before it draws them, so every way of drawing a frame does.
//!
//! The terminal's text grid is the production caller; sprite grids and
//! tile-based scenes are the same primitive.

use std::sync::{Arc, Mutex};

use pixelflow_core::lattice::cell_grid::fill_tiles;
use pixelflow_core::{
    CellGridInputs, CellGridKernels, CellGridMetrics, CellGridShape, CellGridSlots, IndexRange,
    PlaneRegion, TileTable, UniformBlock,
};

use crate::render::packed::{PackedFrame, PackedManifold, pack_scalar};
use crate::scene3d::Rgba;

/// The current specialization of a grid for the platform frame.
/// Shape and metric changes recompile. Cell or atlas edits only bind a new snapshot.
#[derive(Default)]
pub struct CellGridView {
    current: Option<Specialization>,
}

struct Specialization {
    shape: CellGridShape,
    metrics: CellGridMetrics,
    grid: [u32; 2],
    packed: PackedManifold,
    tiled: Tiled,
    inputs: CellGridInputs,
    border: u32,
}

/// The two tables a frame samples.
pub struct CellGridTables {
    /// Per-cell glyph and color data, row by row.
    pub cells: Arc<Vec<f32>>,
    /// The coverage atlas.
    pub atlas: CellAtlas,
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
#[derive(Default)]
struct Tiled(Mutex<Option<(Arc<TileTable>, PackedManifold)>>);

impl Tiled {
    /// `frame` of the program that `bind` makes for `table`.
    fn frame(
        &self,
        table: Arc<TileTable>,
        bind: impl FnOnce(Arc<TileTable>) -> PackedManifold,
        frame: impl FnOnce(&PackedManifold) -> PackedFrame,
    ) -> PackedFrame {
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
        self.current.as_ref().is_some_and(|view| {
            view.shape == shape
                && view.metrics == metrics
                && view.border == pack_scalar(border, view.packed.shifts())
        })
    }

    /// Bind a snapshot. The shape must describe the atlas after all new tiles
    /// have been allocated. In-flight frames retain their original bindings.
    pub fn frame(
        &mut self,
        shape: CellGridShape,
        metrics: CellGridMetrics,
        border: [f32; 4],
        tables: CellGridTables,
    ) -> CellGridPackedFrame {
        let shifts = super::pixel::packed_shifts_of::<super::color::PlatformPixel>("CellGridView");
        let border = pack_scalar(border, shifts);
        let view = match self.current.as_mut() {
            Some(view) if view.shape == shape && view.metrics == metrics => view,
            _ => {
                let kernels = shape.specialized_channels(metrics);
                let grid = shape.grid_extent(&metrics);
                // Border pixels are painted separately. Compile for the domain
                // that actually samples the field, even on a padded window.
                let packed = compile_channels(grid.map(|n| n.max(1)), &kernels, shifts);
                self.current.insert(Specialization {
                    shape,
                    metrics,
                    packed,
                    tiled: Tiled::default(),
                    inputs: kernels.inputs,
                    border,
                    grid,
                })
            }
        };
        view.border = border;
        let cells = view.inputs.cells.snapshot(tables.cells);
        let frame = match tables.atlas {
            CellAtlas::Texels(texels) => view
                .packed
                .frame_for(&[cells, view.inputs.atlas.snapshot(texels)]),
            CellAtlas::Tiles(table) => view.tiled.frame(
                table,
                |table| view.packed.with_tiles(view.inputs.atlas, table),
                |program| program.frame_for(&[cells]),
            ),
        };
        CellGridPackedFrame {
            frame,
            grid: view.grid,
            border,
            cell_px: cell_px(&metrics),
        }
    }
}

/// A cell grid compiled for one shape and one pixel byte order.
///
/// Compile once per shape ([`CellGridPackedManifold::compile`]) — only an
/// extent recompiles anything — lay out a metric with
/// [`CellGridPackedManifold::params`], and stamp per-frame data into it with
/// [`CellGridPackedManifold::frame`].
pub struct CellGridPackedManifold {
    shape: CellGridShape,
    inputs: CellGridInputs,
    slots: CellGridSlots,
    /// The word painted over the frame indices outside the grid, packed for
    /// this program's shifts. Not in the kernel: a constant on a range is
    /// data, and a program is not recompiled to change its background.
    border: u32,
    packed: PackedManifold,
    tiled: Tiled,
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

impl CellGridPackedParams {
    /// The frame indices the grid covers at this metric.
    #[must_use]
    pub fn grid_range(&self) -> IndexRange {
        IndexRange::new(0, 0, self.grid[0] as usize, self.grid[1] as usize)
    }
}

fn compile_channels<S>(
    extent: [u32; 2],
    kernels: &CellGridKernels<S>,
    shifts: [u32; 4],
) -> PackedManifold {
    PackedManifold::compile(&Rgba::from(&kernels.channels), shifts, extent)
}

impl CellGridPackedManifold {
    /// Compose and JIT-compile the packed program for `shape`, with
    /// `default_bg` (linear RGBA) painted outside the grid and `shifts[c]`
    /// giving the bit position of channel `c` in `(r, g, b, a)` order —
    /// `[0, 8, 16, 24]` for `Rgba8`, `[16, 8, 0, 24]` for `Bgra8`.
    ///
    /// # Panics
    ///
    /// Panics on a degenerate shape, on shifts that are not a permutation
    /// of the four byte lanes, if the composed kernel's buffer reads do not
    /// merge to exactly one cell slot and one atlas slot, or if compilation
    /// fails.
    #[must_use]
    pub fn compile(shape: CellGridShape, default_bg: [f32; 4], shifts: [u32; 4]) -> Self {
        let kernels = shape.channel_kernels();
        let packed = compile_channels([shape.frame_w, shape.frame_h], &kernels, shifts);
        let CellGridKernels { inputs, slots, .. } = kernels;
        Self {
            shape,
            inputs,
            slots,
            border: pack_scalar(default_bg, shifts),
            packed,
            tiled: Tiled::default(),
        }
    }

    /// The shape this program was compiled for.
    #[must_use]
    pub fn shape(&self) -> &CellGridShape {
        &self.shape
    }

    /// The byte lanes this program's kernel packs into.
    #[must_use]
    pub fn shifts(&self) -> [u32; 4] {
        self.packed.shifts()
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
    ) -> CellGridPackedFrame {
        let cells = self.inputs.cells.snapshot(cells);
        let frame = match atlas.into() {
            CellAtlas::Texels(texels) => self
                .packed
                .frame_with_inputs(&[cells, self.inputs.atlas.snapshot(texels)], &params.block),
            CellAtlas::Tiles(table) => self.tiled.frame(
                table,
                |table| self.packed.with_tiles(self.inputs.atlas, table),
                |program| program.frame_with_inputs(&[cells], &params.block),
            ),
        };
        CellGridPackedFrame {
            frame,
            grid: params.grid,
            border: self.border,
            cell_px: params.cell_px,
        }
    }
}

/// One frame of a packed cell grid: the compiled program with its memory and
/// metric bound, the index range the grid covers, and the word outside it.
/// Cheap to clone.
///
/// **The two-summand union, specialized.** The grid's kernel answers for
/// [`Self::grid_range`] and the constant border answers for the rest; the two
/// are disjoint by construction, so nothing arbitrates between them and no
/// mask is multiplied through a program every pixel of the frame runs.
#[derive(Clone)]
pub struct CellGridPackedFrame {
    frame: PackedFrame,
    /// The grid's device-pixel extent, not the range itself: a grid is
    /// anchored at the frame origin, so two of a range's four numbers are
    /// structurally zero — and this value travels inside a `Scene`, on the
    /// stack, once per frame.
    grid: [u32; 2],
    border: u32,
    /// Pixel rows per row of cells.
    cell_px: f32,
}

impl CellGridPackedFrame {
    #[must_use]
    pub fn band_rows(&self) -> usize {
        self.frame.manifold().preferred_band_rows()
    }

    /// The byte lanes these words are packed into.
    #[must_use]
    pub fn shifts(&self) -> [u32; 4] {
        self.frame.shifts()
    }

    /// The frame indices the grid covers.
    #[must_use]
    pub fn grid_range(&self) -> IndexRange {
        IndexRange::new(0, 0, self.grid[0] as usize, self.grid[1] as usize)
    }

    /// Collapse the pixel index band `band` into `out`, a plane of `u32`
    /// words whose rows are `stride` pixels apart and whose first element is
    /// the band's first index.
    ///
    /// The band is an [`IndexRange`] and not a coordinate: *where* a frame's
    /// samples are taken is the frame's business (pixel centers), and what a
    /// caller chooses is *which* samples. The grid's program is collapsed
    /// over `band ∩ grid_range()`; the rest of the band is painted with the
    /// border word.
    ///
    /// Tiles of the atlas that these rows sample and nobody has computed are
    /// computed here first, on this thread.
    ///
    /// # Panics
    ///
    /// Panics if the band starts at a column other than 0, its width is zero,
    /// `stride` is less than it, or `out` cannot hold the band. Panics if a
    /// cell names a tile outside a [`TileTable`].
    pub fn collapse_rows(&self, band: IndexRange, out: &mut [u32], stride: usize) {
        assert_eq!(
            band.x0(),
            0,
            "CellGridPackedFrame::collapse_rows: a frame band starts at column 0"
        );
        let claim = self.grid_range().intersect(&band);
        if !claim.is_empty() {
            fill_tiles(self.frame.manifold(), claim, self.cell_px);
            self.frame.collapse_rows(
                PlaneRegion::rows(claim.width(), claim.y0(), claim.rows()),
                out,
                stride,
            );
        }
        band.paint_complement(claim, out, stride, self.border);
    }
}
