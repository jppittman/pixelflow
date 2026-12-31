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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::Pixel;
    use crate::render::color::Rgba8;
    use crate::render::packed::packed_kernel;
    use crate::render::renderer::tests::drawn_by;
    use pixelflow_core::{CellGridFrame, CellGridProgram};
    use pixelflow_ir::arena::BufferIdentity;
    use pixelflow_ir::{ExprArena, ExprId};

    /// The 2x1 grid's shape and metric: 4x4-point cells over a 2-tile atlas
    /// of 4x4-content tiles with 1-texel aprons (12x6 texels), in a 12x6
    /// frame.
    const TINY_SHAPE: CellGridShape = CellGridShape {
        cols: 2,
        rows: 1,
        atlas_width: 12,
        atlas_height: 6,
        frame_w: 12,
        frame_h: 6,
    };
    const TINY_METRICS: CellGridMetrics = CellGridMetrics {
        cell_w: 4.0,
        cell_h: 4.0,
        density: 1.0,
        tile_w: 4,
        tile_h: 4,
        scale: 1.0,
    };

    /// Two 4x4-content tiles with 1-texel aprons: tile 0 solid coverage 1,
    /// tile 1 the coverage `fill` field.
    fn two_tile_atlas(fill: f32) -> Vec<f32> {
        let (aw, slot) = (12usize, 6usize);
        let mut atlas = vec![0.0f32; aw * 6];
        for r in 0..4 {
            for c in 0..4 {
                atlas[(1 + r) * aw + 1 + c] = 1.0;
                atlas[(1 + r) * aw + slot + 1 + c] = fill;
            }
        }
        atlas
    }

    /// A 2×1 grid over a 2-tile atlas: tile A solid coverage 1, tile B a
    /// half-coverage field. Colors chosen so every channel distinguishes
    /// fg, bg, and the default background.
    fn tiny_scene() -> (CellGridProgram, Arc<Vec<f32>>, Arc<Vec<f32>>) {
        let program = CellGridProgram::compile(TINY_SHAPE, [0.9, 0.8, 0.7, 0.6]);
        // Cell 0 → tile 0, red-on-black; cell 1 → tile 1, white-on-blue.
        let cells = vec![
            1.0, 1.0, /* uv */ 1.0, 0.0, 0.0, 1.0, /* fg */ 0.0, 0.0, 0.0,
            1.0, /* bg */
            7.0, 1.0, /* uv */ 1.0, 1.0, 1.0, 1.0, /* fg */ 0.0, 0.0, 1.0,
            1.0, /* bg */
        ];
        (program, Arc::new(cells), Arc::new(two_tile_atlas(0.5)))
    }

    /// The whole `w x h` frame as one index band.
    fn whole(w: usize, h: usize) -> IndexRange {
        IndexRange::new(0, 0, w, h)
    }

    /// Collapse one channel over pixel centers into a dense w×h plane —
    /// the four-channel oracle the pack is checked against.
    fn plane(frame: &CellGridFrame, channel: usize, w: usize, h: usize) -> Vec<f32> {
        let mut dense = vec![0.0f32; h * w];
        frame.collapse_channel_rows(channel, whole(w, h), &mut dense, w);
        dense
    }

    fn reachable_nodes(arena: &ExprArena, root: ExprId) -> usize {
        arena.at(root).node_count()
    }

    /// Research harness: dump the packed kernel's machine code and hot-loop
    /// it in one process, so a sampling profiler's addresses correlate to
    /// the dumped bytes exactly. `PIXELFLOW_CODE_DUMP=<path>` receives the
    /// raw bytes; the base pointer prints to stdout.
    #[test]
    #[ignore = "manual profiling harness"]
    fn profile_dump_packed_kernel() {
        let shape = CellGridShape {
            cols: 213,
            rows: 66,
            atlas_width: 64,
            atlas_height: 32,
            frame_w: 2560,
            frame_h: 1584,
        };
        let metrics = CellGridMetrics {
            cell_w: 12.0,
            cell_h: 24.0,
            density: 1.0,
            tile_w: 12,
            tile_h: 24,
            scale: 1.0,
        };
        let program = CellGridPackedManifold::compile(shape, [0.1, 0.1, 0.1, 1.0], [0, 8, 16, 24]);
        // The program's own code: the cache hands back the entry it compiled.
        let linked = pixelflow_codegen::jit_cache::compile(
            &packed_kernel(
                &Rgba::from(&shape.channel_kernels().channels),
                [0, 8, 16, 24],
            ),
            pixelflow_ir::LatticeShape::new([shape.frame_w, shape.frame_h]),
        )
        .expect("compile");
        let code = linked.kernel.as_bytes();
        println!(
            "CODE_BASE=0x{:x} CODE_LEN={}",
            code.as_ptr() as usize,
            code.len()
        );
        if let Ok(path) = std::env::var("PIXELFLOW_CODE_DUMP") {
            std::fs::write(&path, code).expect("dump write failed");
        }
        let mut atlas = vec![0.0f32; shape.atlas_len()];
        for (i, t) in atlas.iter_mut().enumerate() {
            *t = ((i * 7) % 11) as f32 / 10.0;
        }
        let mut cells = vec![0.0f32; shape.cells_len()];
        for (i, c) in cells.iter_mut().enumerate() {
            *c = ((i * 13) % 17) as f32 / 16.0;
        }
        let frame = program.frame(&program.params(&metrics), Arc::new(cells), Arc::new(atlas));
        let (w, h) = (2560usize, 1584usize);
        let mut out = vec![0u32; w * h];
        for _ in 0..150 {
            frame.collapse_rows(whole(w, h), &mut out, w);
            std::hint::black_box(&out);
        }
    }

    /// `Rgba8`'s byte lanes: little-endian `[r, g, b, a]`.
    const RGBA_SHIFTS: [u32; 4] = [0, 8, 16, 24];
    /// `Bgra8`'s byte lanes: little-endian `[b, g, r, a]`.
    const BGRA_SHIFTS: [u32; 4] = [16, 8, 0, 24];

    /// The border word a partially-covering scene paints is the production
    /// pixel conversion, not a restatement of it: `pack_scalar` — the one
    /// definition `CellGridPackedManifold::compile` uses — must agree with
    /// `Pixel::from_rgba` composed with `Pixel::to_u32` for the format whose
    /// shifts it was given.
    #[test]
    fn border_word_is_the_pixel_conversion() {
        for rgba in [
            [0.0, 0.0, 0.0, 1.0],
            [0.9, 0.8, 0.7, 0.6],
            [1.0, 1.0, 1.0, 1.0],
            [0.1, 0.25, 0.5, 0.75],
        ] {
            let [r, g, b, a] = rgba;
            assert_eq!(
                pack_scalar(rgba, RGBA_SHIFTS),
                Rgba8::from_rgba(r, g, b, a).to_u32(),
                "border word for {rgba:?}"
            );
        }
    }

    /// Collapse packed pixels over pixel centers into a dense w×h plane.
    fn packed_plane(frame: &CellGridPackedFrame, w: usize, h: usize) -> Vec<u32> {
        let mut dense = vec![0u32; h * w];
        frame.collapse_rows(whole(w, h), &mut dense, w);
        dense
    }

    #[test]
    fn aligned_bands_leave_the_window_border_to_the_grid() {
        use crate::render::{Frame, color::PlatformPixel, scene::Scene};
        let shape = CellGridShape {
            rows: 5,
            frame_w: 11,
            frame_h: 23,
            ..TINY_SHAPE
        };
        let border = [0.2, 0.4, 0.6, 1.];
        let (_, cells, atlas) = tiny_scene();
        let cells = Arc::new(cells.repeat(5));
        let fixed = CellGridView::default().frame(
            shape,
            TINY_METRICS,
            border,
            CellGridTables {
                cells: cells.clone(),
                atlas: atlas.clone().into(),
            },
        );
        assert_eq!(fixed.band_rows(), 4);
        let uniform = super::super::scene::compile_platform_cell_grid(shape, border);
        let expected = packed_plane(
            &uniform.frame(&uniform.params(&TINY_METRICS), cells, atlas),
            11,
            23,
        );
        let scene = Scene::CellGrid(fixed);
        for workers in [1, 3, 12] {
            let pixels = Frame::<PlatformPixel>::new(11, 23);
            let mut pixels = drawn_by(workers, &scene, pixels);
            assert_eq!(pixels.as_u32_slice_mut(), expected.as_slice());
        }
    }

    #[test]
    fn fixed_geometry_matches_uniform_frames_across_metric_changes() {
        let (_, cells, atlas) = tiny_scene();
        let border = [0.2, 0.4, 0.6, 1.];
        let reference = super::super::scene::compile_platform_cell_grid(TINY_SHAPE, border);
        let mut view = CellGridView::default();
        for scale in [1., 1.25, 1.5, 2., 1.] {
            let metrics = CellGridMetrics {
                scale,
                ..TINY_METRICS
            };
            assert!(!view.matches(TINY_SHAPE, metrics, border));
            let frame = view.frame(
                TINY_SHAPE,
                metrics,
                border,
                CellGridTables {
                    cells: cells.clone(),
                    atlas: atlas.clone().into(),
                },
            );
            let program = &view.current.as_ref().unwrap().packed;
            assert!(program.uniforms().is_empty());

            let expected =
                reference.frame(&reference.params(&metrics), cells.clone(), atlas.clone());
            assert_eq!(
                packed_plane(&frame, 12, 6),
                packed_plane(&expected, 12, 6),
                "scale {scale}"
            );
            assert!(view.matches(TINY_SHAPE, metrics, border));
        }
    }

    #[test]
    fn fixed_geometry_folds_metric_arithmetic() {
        use pixelflow_ir::{ExprData, LatticeShape, OpKind};
        use pixelflow_search::runtime::optimize_runtime;
        let shape = CellGridShape {
            cols: 200,
            rows: 60,
            frame_w: 2000,
            frame_h: 960,
            atlas_width: 216,
            atlas_height: 198,
        };
        let metrics = CellGridMetrics {
            cell_w: 10.,
            cell_h: 16.,
            tile_w: 16,
            tile_h: 16,
            scale: 1.,
            density: 1.,
        };
        for (label, channels) in [
            ("uniform", shape.channel_kernels().channels),
            ("fixed", shape.specialized_channels(metrics).channels),
        ] {
            let kernel = packed_kernel(
                &Rgba::from(&channels),
                super::super::pixel::packed_shifts_of::<super::super::color::PlatformPixel>("test"),
            );
            let optimized = optimize_runtime(
                kernel.term(),
                LatticeShape::new([shape.frame_w, shape.frame_h]),
            )
            .expect("grid optimization");
            let (out, root) = &*optimized;
            let mut counts = std::collections::BTreeMap::new();
            let mut constants = Vec::new();
            for node in out.dag().iter() {
                *counts.entry(format!("{:?}", node.kind())).or_insert(0usize) += 1;
                if let ExprData::Const(v) = *node {
                    constants.push(f32::from_bits(v.bits()));
                }
            }
            eprintln!(
                "{label}: {} reachable, {counts:?}, {constants:?}",
                reachable_nodes(out, *root)
            );
            if label == "fixed" {
                assert!(
                    out.dag()
                        .iter()
                        .all(|n| !matches!(n.kind(), OpKind::Div | OpKind::Recip))
                );
                for value in [0.1, 0.0625, 16.5] {
                    assert!(constants.contains(&value), "missing {value}");
                }
            }
        }
    }

    /// **The parity oracle: the packed collapse against the four channel
    /// collapses composed with the scalar pack.** This is the crate's
    /// correctness proof for the pack, so what it promises has to be exactly
    /// what holds.
    ///
    /// It promises **±1 in a channel byte**, not `u32` equality, and the two
    /// halves of this test say where each holds:
    ///
    /// - Where the metric's arithmetic is exact — an integral grid extent,
    ///   cell extents that are powers of two — the two agree **exactly**, and
    ///   that is asserted with no epsilon.
    /// - Where it is not, they may differ by one unit in the last place of a
    ///   channel byte, and that is asserted as a bound.
    ///
    /// **Why it stopped being exact everywhere.** The metric is a block of
    /// `Uniform`s now, and a uniform leaf is opaque to the folder: no rewrite
    /// can look inside it. So the packed arena and a standalone channel arena
    /// no longer extract the same schedule for the subexpression they share —
    /// before, the metric folded to constants and the two coincided. The
    /// *channel planes themselves are bit-identical* to the pre-uniform tree;
    /// what moved is only which of two equally valid schedules the packed
    /// program's shared subterm gets — "extraction is a function of the
    /// arena and of the lattice shape, not of the expression alone."
    /// AGENTS.md's "within a target, the optimizer may still produce a
    /// different answer than the unoptimized code" is the general statement.
    ///
    /// A real miscompile — a lost channel, a swapped lane, a wrong cell —
    /// moves a byte by far more than one step, and the exact half below would
    /// catch it outright.
    ///
    /// **The tolerant clause rests on one pixel.** As written, the 401x197
    /// fixture differs on exactly **1 of 78,997**, and nothing asserts that it
    /// differs at all — an assertion that it must would fail on an
    /// improvement, which is the wrong way round. So read `0 of 78997` in the
    /// output below as **coverage lapsed**, not as the invariant tightening:
    /// it means extraction happened to coincide again and the ±1 clause is no
    /// longer exercised by anything. The data matters as much as the metric
    /// here — a two-tile atlas of 0, ½ and 1 puts no packed byte near a
    /// rounding boundary and reports 0 whatever the schedule does, which is
    /// why this fixture carries its own.
    #[test]
    fn packed_bake_agrees_with_channel_bakes_under_both_byte_orders() {
        // Two fixtures. The small one is tiny_scene's 8×4 grid in a 12×6
        // frame, whose margins put default_bg through the pack too, at a
        // metric whose arithmetic is exact. The large one is a fractional
        // metric over enough pixels for a schedule difference to actually
        // appear — at 72 pixels it never would, and a bound nothing exercises
        // is a bound nobody has checked.
        let (small, cells, atlas) = tiny_scene();
        let big_shape = CellGridShape {
            cols: 40,
            rows: 24,
            atlas_width: 64,
            atlas_height: 32,
            frame_w: 401,
            frame_h: 197,
        };
        // Coverage and colour values that are not all exact halves and ones:
        // a schedule difference only shows where a packed byte sits near a
        // rounding boundary, and a two-tile atlas of 0/½/1 never puts one
        // there.
        let big_atlas = Arc::new(
            (0..big_shape.atlas_len())
                .map(|i| ((i * 7) % 11) as f32 / 10.0)
                .collect::<Vec<f32>>(),
        );
        let big_cells = Arc::new(
            (0..big_shape.cells_len())
                .map(|i| ((i * 13) % 17) as f32 / 16.0)
                .collect::<Vec<f32>>(),
        );
        let big = CellGridProgram::compile(big_shape, [0.9, 0.8, 0.7, 0.6]);
        let fractional = CellGridMetrics {
            cell_w: 9.7,
            cell_h: 7.3,
            density: 0.37,
            ..TINY_METRICS
        };

        for (program, cells, atlas, metrics, w, h, exact) in [
            (&small, &cells, &atlas, TINY_METRICS, 12usize, 6usize, true),
            (&big, &big_cells, &big_atlas, fractional, 401, 197, false),
        ] {
            let frame = program.frame(&program.params(&metrics), cells.clone(), atlas.clone());
            let planes: [Vec<f32>; 4] = core::array::from_fn(|c| plane(&frame, c, w, h));
            for shifts in [RGBA_SHIFTS, BGRA_SHIFTS] {
                let packed =
                    CellGridPackedManifold::compile(*program.shape(), [0.9, 0.8, 0.7, 0.6], shifts);
                let got = packed_plane(
                    &packed.frame(&packed.params(&metrics), cells.clone(), atlas.clone()),
                    w,
                    h,
                );
                let mut differing = 0usize;
                for i in 0..w * h {
                    let want = pack_scalar(
                        [planes[0][i], planes[1][i], planes[2][i], planes[3][i]],
                        shifts,
                    );
                    if got[i] == want {
                        continue;
                    }
                    differing += 1;
                    for s in shifts {
                        let (a, b) = ((got[i] >> s) & 0xff, (want >> s) & 0xff);
                        assert!(
                            a.abs_diff(b) <= 1,
                            "pixel {i} under shifts {shifts:?} at {metrics:?}: byte at \
                             {s} is {a} against {b} — a schedule difference is one step, \
                             this is not one"
                        );
                    }
                }
                println!(
                    "parity {w}x{h} shifts {shifts:?} exact={exact}: {differing} of {} pixels differ",
                    w * h
                );
                if exact {
                    assert_eq!(
                        differing,
                        0,
                        "an exact metric must pack exactly, and {differing} of {} pixels \
                         disagree under shifts {shifts:?}",
                        w * h
                    );
                } else {
                    // A schedule difference touches a handful of boundary
                    // values; a broken pack touches most of the frame.
                    assert!(
                        differing * 1000 <= w * h,
                        "{differing} of {} pixels differ under shifts {shifts:?} — a \
                         last-bit schedule difference does not reach a tenth of a percent",
                        w * h
                    );
                }
            }
        }
    }

    /// **The restricted collapse writes exactly its own columns.** A grid
    /// that covers its frame is the case that shows it: a store that let a
    /// row's final partial batch overhang would put its spare lanes in
    /// whatever lies past the band, and here that is a sentinel this test
    /// owns rather than padding nobody reads.
    ///
    /// The stride leaves room for such an overhang at 4, 8 and 16 lanes
    /// alike (width 21 rounds up to 24, 24 and 32; the stride is 40), so a
    /// store that overhung at any vector width would be seen. An odd width
    /// is still needed — the batch must be partial for there to be spare
    /// lanes at all.
    ///
    /// Every other fixture in this module has a grid narrower than its frame,
    /// where an overhang would land in border columns that are painted over
    /// immediately afterwards and so could not be seen at all.
    #[test]
    fn a_grid_that_covers_its_frame_writes_no_further_than_the_frame() {
        const SENTINEL: u32 = 0xdead_beef;
        let shape = CellGridShape {
            cols: 3,
            rows: 1,
            frame_w: 21,
            frame_h: 5,
            ..TINY_SHAPE
        };
        let metrics = CellGridMetrics {
            cell_w: 7.0,
            cell_h: 8.0,
            ..TINY_METRICS
        };
        let program = CellGridPackedManifold::compile(shape, [0.0, 0.0, 0.0, 1.0], RGBA_SHIFTS);
        let params = program.params(&metrics);
        assert_eq!(
            params.grid_range(),
            IndexRange::new(0, 0, 21, 5),
            "the grid must cover the frame, or the overhang lands in border \
             columns and is painted over before anyone can see it"
        );
        let cells = Arc::new(
            (0..3)
                .flat_map(|i| {
                    [
                        1.0 + 6.0 * (i % 2) as f32,
                        1.0,
                        1.0,
                        0.5,
                        0.25,
                        1.0,
                        0.1,
                        0.2,
                        0.3,
                        1.0,
                    ]
                })
                .collect::<Vec<f32>>(),
        );
        let frame = program.frame(&params, cells, Arc::new(two_tile_atlas(0.5)));

        // 40, not 24: see the discriminating-quantity paragraph above.
        let stride = 40;
        let mut plane = vec![SENTINEL; 5 * stride];
        frame.collapse_rows(whole(21, 5), &mut plane, stride);
        for row in 0..5 {
            for col in 21..stride {
                assert_eq!(
                    plane[row * stride + col],
                    SENTINEL,
                    "the collapse wrote past its own 21 columns at ({row}, {col})"
                );
            }
            assert!(
                plane[row * stride..row * stride + 21]
                    .iter()
                    .all(|&w| w != SENTINEL),
                "row {row} was not filled at all, so the check above is vacuous"
            );
        }
    }

    #[test]
    fn packed_bake_parity_holds_on_an_asymmetric_grid() {
        // The 1×2 grid from the row-offset test (cols ≠ rows, per-row
        // colors), sampled 6×10 so the right and bottom margins exercise a
        // non-gray default background through every channel's shift.
        let shape = CellGridShape {
            cols: 1,
            rows: 2,
            frame_w: 6,
            frame_h: 10,
            ..TINY_SHAPE
        };
        let default_bg = [0.25, 0.5, 0.75, 1.0];
        let cells = Arc::new(vec![
            1.0, 1.0, /* row0 fg */ 1.0, 0.0, 0.0, 1.0, /* bg */ 0.0, 0.0, 0.0, 1.0, 7.0,
            1.0, /* row1 fg */ 0.0, 0.0, 1.0, 1.0, /* bg */ 1.0, 1.0, 1.0, 1.0,
        ]);
        let atlas = Arc::new(two_tile_atlas(0.5));
        let (w, h) = (6, 10);
        let program = CellGridProgram::compile(shape, default_bg);
        let frame = program.frame(&program.params(&TINY_METRICS), cells.clone(), atlas.clone());
        let planes: [Vec<f32>; 4] = core::array::from_fn(|c| plane(&frame, c, w, h));
        let packed = CellGridPackedManifold::compile(shape, default_bg, RGBA_SHIFTS);
        let got = packed_plane(
            &packed.frame(&packed.params(&TINY_METRICS), cells, atlas),
            w,
            h,
        );
        for i in 0..w * h {
            let expected = pack_scalar(
                [planes[0][i], planes[1][i], planes[2][i], planes[3][i]],
                RGBA_SHIFTS,
            );
            assert_eq!(
                got[i], expected,
                "pixel {i}: {:#010x} != {:#010x}",
                got[i], expected
            );
        }
    }

    /// **A resize that keeps the shape is a parameter write.** One packed
    /// program, re-parameterized to a second metric, draws exactly what a
    /// separately constructed program built for that metric draws — and the
    /// two programs are the same compiled code.
    #[test]
    fn a_new_metric_reuses_the_compiled_program() {
        let shape = CellGridShape {
            cols: 2,
            rows: 2,
            frame_w: 20,
            frame_h: 20,
            ..TINY_SHAPE
        };
        let small = TINY_METRICS;
        let large = CellGridMetrics {
            cell_w: 8.0,
            cell_h: 8.0,
            ..TINY_METRICS
        };
        let cells = Arc::new(
            (0..4)
                .flat_map(|i| {
                    let f = i as f32;
                    [1.0, 1.0, f * 0.25, 0.5, 0.75, 1.0, 0.1, 0.2, 0.3, 1.0]
                })
                .collect::<Vec<f32>>(),
        );
        let atlas = Arc::new(two_tile_atlas(0.5));
        let bg = [0.9, 0.8, 0.7, 0.6];

        let a = CellGridPackedManifold::compile(shape, bg, RGBA_SHIFTS);
        let b = CellGridPackedManifold::compile(shape, bg, RGBA_SHIFTS);
        let compiled = || {
            pixelflow_codegen::jit_cache::compile(
                &packed_kernel(&Rgba::from(&shape.channel_kernels().channels), RGBA_SHIFTS),
                pixelflow_ir::LatticeShape::new([shape.frame_w, shape.frame_h]),
            )
            .expect("compile")
            .kernel
        };
        assert!(
            Arc::ptr_eq(&compiled(), &compiled()),
            "one shape, one compiled kernel — the JIT cache is keyed on the \
             extents and the leaf slots, and a metric is neither"
        );

        let at_small = packed_plane(
            &a.frame(&a.params(&small), cells.clone(), atlas.clone()),
            20,
            20,
        );
        let from_write = packed_plane(
            &a.frame(&a.params(&large), cells.clone(), atlas.clone()),
            20,
            20,
        );
        let fresh = packed_plane(&b.frame(&b.params(&large), cells, atlas), 20, 20);
        assert_eq!(
            from_write, fresh,
            "the metric written into the block is not the metric the kernel read"
        );
        assert_ne!(
            at_small, from_write,
            "the two metrics must differ, or the equality above proves nothing"
        );
        // And the border moved with the metric: 2 cells of 4 points cover 8
        // pixels of the 20-wide frame, 2 of 8 cover 16.
        assert_eq!(a.params(&small).grid_range(), IndexRange::new(0, 0, 8, 8));
        assert_eq!(a.params(&large).grid_range(), IndexRange::new(0, 0, 16, 16));
    }

    /// The packed kernel splices four channel fragments (each with its own
    /// cell reads and atlas taps), and identity-merge must still land them
    /// all in exactly two slots — one per distinct buffer.
    #[test]
    fn packed_kernel_reads_land_in_exactly_two_slots() {
        let shape = CellGridShape {
            frame_w: 8,
            frame_h: 4,
            ..TINY_SHAPE
        };
        let CellGridKernels {
            channels, inputs, ..
        } = shape.channel_kernels();
        let kernel = packed_kernel(&Rgba::from(&channels), RGBA_SHIFTS);
        let linked = kernel.linked();
        let slots = linked.buffers();
        assert_eq!(
            slots.iter().filter(|d| inputs.cells.matches(d)).count(),
            1,
            "all four channels' cell reads, one buffer, one slot"
        );
        assert_eq!(
            slots.iter().filter(|d| inputs.atlas.matches(d)).count(),
            1,
            "all four channels' atlas taps, one slot"
        );
        assert_eq!(slots.len(), 2, "exactly {{Cells, Atlas}}, nothing else");
    }

    /// Pins the packed program's size, in the spirit of
    /// `reads_of_one_buffer_share_a_slot_but_not_nodes`. Before `ExprArena`
    /// hash-consed (Stage C of docs/archive/plans/2026-09-09-exprarena-on-dag.md)
    /// this was 667 = 4 x 157 (each `or` re-splices a whole channel
    /// fragment, and node sharing across the four re-splices was the
    /// e-graph's call, not this arena's) + 4 x 9 (each channel's pack
    /// chain: const 255, mul, const 0, max, const 255, min, trunc, const
    /// shift, shl) + 3 ors. Consing now collapses the repetition *within*
    /// one composed arena for free — the four channels' identical constants
    /// (0, 255, the shift amounts) and identical pack-chain shapes intern to
    /// shared nodes — so the pinned count fell to 123 without touching the
    /// e-graph or `Gather`'s visibility to it. ColorCube drops the low
    /// byte's identity shift, leaving 122. Deriving three reciprocals and two offsets
    /// from six raw metrics replaces eight uniforms, adding three nodes.
    #[test]
    fn packed_kernel_node_count_is_the_channel_kernels_plus_the_pack() {
        let shape = CellGridShape {
            frame_w: 8,
            frame_h: 4,
            ..TINY_SHAPE
        };
        let kernel = packed_kernel(&Rgba::from(&shape.channel_kernels().channels), RGBA_SHIFTS);
        assert_eq!(
            kernel.linked().term().node_count(),
            125,
            "composed packed node count (4 channels, hash-consed, plus the pack)"
        );
    }

    /// **What the optimizer selects for the terminal's packed frame program
    /// is pinned** at a frame, under both pixel orders. This is the program
    /// `CellGridPackedManifold::compile` hands the optimizer: four channels
    /// over the cell and atlas reads, packed by three shifts. Saturation stops
    /// at the class cap, so what is selected depends on the order classes
    /// settle in, which is the thing a change to how the e-graph holds a
    /// shift's count moves without moving the cost.
    ///
    /// Pinned as a structural digest of the arena the choices materialize to
    /// (`crate::test_support::program_digest`), through the runtime tier's
    /// entry, the same on every ISA tier.
    #[test]
    fn the_cell_grid_program_selects_what_it_selected() {
        use crate::test_support::program_digest;
        use pixelflow_search::runtime::optimize_runtime;

        const FRAME_SHAPE: CellGridShape = CellGridShape {
            cols: 80,
            rows: 24,
            atlas_width: 1024,
            atlas_height: 512,
            frame_w: 1920,
            frame_h: 1080,
        };
        let observed: Vec<([u32; 4], u64)> = [RGBA_SHIFTS, BGRA_SHIFTS]
            .map(|shifts| {
                let channels = FRAME_SHAPE.channel_kernels().channels;
                let kernel = packed_kernel(&Rgba::from(&channels), shifts);
                let lattice =
                    pixelflow_ir::LatticeShape::new([FRAME_SHAPE.frame_w, FRAME_SHAPE.frame_h]);
                let optimized = optimize_runtime(kernel.term(), lattice)
                    .unwrap_or_else(|_| panic!("shifts {shifts:?}: the program declined"));
                let (out, out_root) = &*optimized;
                // Cell boundaries depend on exact reciprocals. The scheduler
                // must be able to compute them outside both traversal axes.
                use pixelflow_ir::OpKind;
                let variance = pixelflow_ir::variance::table(out.dag());
                let mut divisions = 0;
                for node in out.dag().iter() {
                    assert_ne!(node.kind(), OpKind::Recip);
                    if node.kind() == OpKind::Div {
                        assert!(variance[node].is_const());
                        divisions += 1;
                    }
                }
                assert_eq!(divisions, 3);
                assert!(
                    out.dag().iter().any(|n| n.kind() == OpKind::NegMulAdd),
                    "cell grid should fuse subtract-product into NegMulAdd"
                );
                (shifts, program_digest(out, *out_root))
            })
            .into();
        assert_eq!(
            observed, SELECTED_CELL_GRID_DIGESTS,
            "(shifts, digest): the optimizer selected other programs than the ones recorded"
        );
    }

    /// `(shifts, digest)` under `RGBA_SHIFTS` then `BGRA_SHIFTS`: the
    /// selection the production optimizer makes for the cell-grid program.
    // See docs/results/2026-12-26-neg-mul-add-fusion.md for the program comparison.
    const SELECTED_CELL_GRID_DIGESTS: [([u32; 4], u64); 2] = [
        (RGBA_SHIFTS, 0x4fd2_3f16_7f31_c5a6),
        (BGRA_SHIFTS, 0xcc3b_e036_6086_b327),
    ];

    #[test]
    fn packed_row_offset_band_matches_the_full_bake() {
        // Mirrors `baking_a_row_offset_band_samples_the_correct_absolute_row`
        // for the packed path: a collapse starting at y0 = 4 must reproduce
        // rows 4..8 of the full one exactly (u32 equality — these are packed
        // pixels, not floats).
        let shape = CellGridShape {
            cols: 1,
            rows: 2,
            frame_w: 4,
            frame_h: 8,
            ..TINY_SHAPE
        };
        let program = CellGridPackedManifold::compile(shape, [0.0; 4], RGBA_SHIFTS);
        let cells = Arc::new(vec![
            1.0, 1.0, /* row0 fg */ 1.0, 0.0, 0.0, 1.0, /* bg */ 0.0, 0.0, 0.0, 1.0, 7.0,
            1.0, /* row1 fg */ 0.0, 0.0, 1.0, 1.0, /* bg */ 1.0, 1.0, 1.0, 1.0,
        ]);
        let frame = program.frame(
            &program.params(&TINY_METRICS),
            cells,
            Arc::new(two_tile_atlas(0.5)),
        );

        let full = packed_plane(&frame, 4, 8);

        let mut offset = vec![0u32; 4 * 4];
        frame.collapse_rows(IndexRange::new(0, 4, 4, 4), &mut offset, 4);
        assert_eq!(
            offset,
            full[4 * 4..],
            "the offset collapse disagrees with the full one"
        );
    }

    #[test]
    #[should_panic(expected = "permutation of the byte lanes")]
    fn overlapping_pack_shifts_are_refused() {
        let shape = CellGridShape {
            cols: 1,
            rows: 1,
            frame_w: 4,
            frame_h: 4,
            ..TINY_SHAPE
        };
        // R and B both at bit 0: the OR would blend two channels' bytes.
        let _refused = CellGridPackedManifold::compile(shape, [0.0; 4], [0, 8, 0, 24]);
    }

    /// **The metric cannot arrive by default.** The packed program declares
    /// arguments, and `PackedManifold::frame` refuses a program that has any —
    /// so the only way to a frame is `frame_with` and a block, which is what
    /// `CellGridPackedManifold::frame` requires a `CellGridPackedParams` for.
    #[test]
    #[should_panic(expected = "argument")]
    fn a_frame_cannot_be_bound_without_its_metric() {
        let shape = CellGridShape {
            frame_w: 8,
            frame_h: 4,
            ..TINY_SHAPE
        };
        let CellGridKernels { channels, .. } = shape.channel_kernels();
        let packed = PackedManifold::compile(&Rgba::from(&channels), RGBA_SHIFTS, [8, 4]);
        assert_eq!(packed.uniforms().len(), 6, "one slot per metric");
        let _refused = packed.frame();
    }

    /// Production saturation telemetry, stage 1 of 2
    /// (docs/results/2026-09-01-production-saturation-telemetry.md): write
    /// the packed cell-grid arena core-term actually compiles, for the
    /// geometries it actually compiles it at, so the measurer in
    /// `pixelflow-search/src/runtime.rs` (`production_telemetry`) can run
    /// `Optimizer::production()` on it under the production tier's caps and
    /// read the `OptimizerStats` (`Optimized::stats`) that `optimize_runtime`
    /// does not return. Lives here because `packed_kernel` is private to
    /// this crate, and stays private itself.
    ///
    /// The shape is core-term's, not a fixture's: `TerminalApp::build_scene`
    /// builds a `CellGridShape` from the snapshot's grid dimensions and the
    /// device-pixel frame those imply (config defaults `cell_width_px: 10`,
    /// `cell_height_px: 16`, `config.rs`, times the display density), plus the
    /// atlas extents of `GlyphAtlas::new(cell_height, density,
    /// ATLAS_CAPACITY = 128)`, whose arithmetic (`atlas.rs:90-98`, PAD = 1) is
    /// restated here and cross-checked against a real `GlyphAtlas` by the
    /// glyph dumper. Shifts are `PlatformColorCube::PACKED_SHIFTS` on macOS
    /// (`RgbaColorCube`, `[0, 8, 16, 24]`). Density 1.0 is the startup
    /// compile, 2.0 the Retina recompile after `WindowCreated`; 120x40 is one
    /// resize.
    ///
    /// **The metric no longer reaches the arena at all** — cell size, sample
    /// density and tile size are uniform slots, and the default background is
    /// a border fill — so the density below survives only in the atlas and
    /// frame *extents* it implies, which are still what the program is
    /// compiled against.
    #[test]
    #[ignore = "telemetry dumper: PIXELFLOW_TELEMETRY_DIR=<dir> cargo test -p pixelflow-graphics --release -- --ignored dump_production_cell_grid_arenas"]
    fn dump_production_cell_grid_arenas() {
        let dir = std::path::PathBuf::from(
            std::env::var("PIXELFLOW_TELEMETRY_DIR").expect("PIXELFLOW_TELEMETRY_DIR must be set"),
        );
        std::fs::create_dir_all(&dir).expect("create dump dir");
        const CELL_W_PT: f32 = 10.0;
        const CELL_H_PT: f32 = 16.0;
        const ATLAS_SLOTS_PER_ROW: u32 = 12; // ceil(sqrt(128))
        const ATLAS_SLOT_ROWS: u32 = 11; // ceil(128 / 12)
        const ATLAS_PAD: u32 = 1;
        for (label, cols, rows, density) in [
            ("80x24_d1", 80u32, 24u32, 1.0f32),
            ("80x24_d2", 80, 24, 2.0),
            ("120x40_d2", 120, 40, 2.0),
        ] {
            let tile_px = (CELL_H_PT * density).round().max(1.0) as u32;
            let slot_px = tile_px + 2 * ATLAS_PAD;
            let cell_w = CELL_W_PT * density;
            let cell_h = CELL_H_PT * density;
            let shape = CellGridShape {
                cols,
                rows,
                atlas_width: ATLAS_SLOTS_PER_ROW * slot_px,
                atlas_height: ATLAS_SLOT_ROWS * slot_px,
                frame_w: (cols as f32 * cell_w).round() as u32,
                frame_h: (rows as f32 * cell_h).round() as u32,
            };
            let kernel = packed_kernel(&Rgba::from(&shape.channel_kernels().channels), RGBA_SHIFTS);
            let (arena, root) = crate::test_support::owned_term(&kernel);
            let name = format!("cellgrid:{label}");
            let path = dir.join(format!("cellgrid_{label}.arena"));
            dump_arena(&arena, root, &name, &path);
            println!(
                "{name}: {} reachable nodes -> {}",
                reachable_nodes(&arena, root),
                path.display()
            );
        }
    }

    /// The two shape-A scene kernels, dumped the way production compiles
    /// them: `bench_scene_chrome`'s chrome sphere and `bench_scene_psychedelic`'s
    /// shader, each as the ONE packed kernel `PackedManifold::compile` hands
    /// the optimizer (four channels packed inside, `If`s on packed words —
    /// S3b), at the gate's 1920×1080 frame. The constructions are the gate
    /// examples' (`pixelflow-runtime/examples/bench_scene_{chrome,psychedelic}.rs`)
    /// restated here because `packed_kernel` is private to this crate and the
    /// gates live in the runtime; a drift between the two would show up as a
    /// node-count difference against the gate's own printout (416,420 for
    /// chrome under `node_count_subtree`).
    ///
    /// Written for the structural-gap inventory
    /// (`docs/results/2026-09-07-corpus-structural-gaps.md`): the 206-dump
    /// corpus had the psychedelic shader only as a single-channel,
    /// hand-transcribed sum and had no chrome kernel at all.
    #[test]
    #[ignore = "telemetry dumper: PIXELFLOW_TELEMETRY_DIR=<dir> cargo test -p pixelflow-graphics --release -- --ignored dump_production_scene_arenas"]
    fn dump_production_scene_arenas() {
        use crate::scene3d::{Hit, Plane, Ray, Rgba, Sphere, checker, sky};
        use pixelflow_core::{Kernel, Uniform};

        let dir = std::path::PathBuf::from(
            std::env::var("PIXELFLOW_TELEMETRY_DIR").expect("PIXELFLOW_TELEMETRY_DIR must be set"),
        );
        std::fs::create_dir_all(&dir).expect("create dump dir");
        const WIDTH: f32 = 1920.0;
        const HEIGHT: f32 = 1080.0;
        let k = Kernel::constant;

        // ── chrome (bench_scene_chrome) ──
        const CENTER: (f32, f32, f32) = (0.0, 0.0, 4.0);
        const RADIUS: f32 = 1.0;
        const FLOOR: f32 = -1.0;
        let ray = Ray::through_screen(WIDTH, HEIGHT);
        let sphere: Hit = Sphere::new([k(CENTER.0), k(CENTER.1), k(CENTER.2)], k(RADIUS)).hit(&ray);
        let world = |ray: &Ray| -> Rgba {
            let floor = Plane::at_height(k(FLOOR)).hit(ray);
            floor.select(
                &checker(&floor.point()[0], &floor.point()[2], &floor.footprint()),
                &sky(ray),
            )
        };
        let mirrored = ray.reflected(sphere.normal());
        let chrome = sphere.select(&world(&mirrored), &world(&ray));

        // ── psychedelic (bench_scene_psychedelic) ──
        let psych_channel = |y_weight: f32, clock: Uniform| -> Kernel {
            let scale = 2.0 / HEIGHT;
            let x = Kernel::x().sub(&k(WIDTH * 0.5)).mul(&k(scale));
            let y = k(HEIGHT * 0.5).sub(&Kernel::y()).mul(&k(scale));
            let time = clock.kernel().add(&k(1.3));
            let r_sq = x.mul(&x).add(&y.mul(&y));
            let radial = r_sq.sub(&k(0.7)).abs();
            let swirl_scale = k(1.0).sub(&radial).mul(&k(5.0));
            let vx = x.mul(&swirl_scale);
            let vy = y.mul(&swirl_scale);
            let phase = time.mul(&k(0.5));
            let sin_w03 = time.mul(&k(0.3)).sin();
            let sin_w20 = time.mul(&k(2.0)).sin();
            let vxp = vx.add(&phase);
            let swirl = vxp
                .sin()
                .add(&k(1.0))
                .mul(&vxp.sub(&vy.add(&phase.mul(&k(0.7)))).abs())
                .mul(&k(0.2))
                .add(&k(0.001));
            let pulse = k(1.0).add(&sin_w20.mul(&k(0.1)));
            let radial_factor = radial.mul(&k(-4.0)).mul(&pulse).exp();
            let raw = y
                .mul(&k(y_weight))
                .add(&sin_w03.mul(&k(0.2)))
                .exp()
                .mul(&radial_factor)
                .div(&swirl);
            raw.div(&raw.abs().add(&k(1.0))).add(&k(1.0)).mul(&k(0.5))
        };
        let clock = Uniform::new(0.0);
        let psychedelic = Rgba::from([
            psych_channel(1.0, clock),
            psych_channel(-1.0, clock),
            psych_channel(-2.0, clock),
            k(1.0),
        ]);

        for (label, color) in [("chrome", &chrome), ("psychedelic", &psychedelic)] {
            let kernel = packed_kernel(color, RGBA_SHIFTS);
            let (arena, root) = crate::test_support::owned_term(&kernel);
            let name = format!("scene:{label}");
            let path = dir.join(format!("scene_{label}.arena"));
            dump_arena(&arena, root, &name, &path);
            println!(
                "{name}: {} reachable nodes, {} tree nodes -> {}",
                reachable_nodes(&arena, root),
                arena.node_count_subtree(root),
                path.display()
            );
        }
    }

    /// A value bound is a child of its fold, so the dump names it: the `R`
    /// line is the header's bits, the body, then the bound's child.
    #[test]
    fn the_dump_writes_a_value_bounds_child() {
        use pixelflow_core::{Kernel, Monoid, Uniform};
        let count = Uniform::new(3.0);
        let kernel =
            Kernel::over_values(Monoid::SUM, &Kernel::constant(0.0), &count.kernel(), |i| {
                Kernel::x().mul(i)
            });
        let (arena, root) = crate::test_support::owned_term(&kernel);
        // Per-process, as the corpus tests' paths are: two test processes at
        // once must not write and remove one file between them.
        let path = std::env::temp_dir().join(format!(
            "the_dump_writes_a_value_bounds_child_{}.arena",
            std::process::id()
        ));
        dump_arena(&arena, root, "value-bound", &path);
        let text = std::fs::read_to_string(&path).expect("read the dump back");
        std::fs::remove_file(&path).expect("remove the dump");

        let nodes: Vec<Vec<&str>> = text
            .lines()
            .map(|line| line.split_whitespace().collect::<Vec<_>>())
            .filter(|f| !matches!(f[0], "#" | "name" | "buf" | "uni" | "root"))
            .collect();
        let uniform = nodes.iter().position(|f| f[0] == "Un").expect("an Un line");
        let [fold] = nodes
            .iter()
            .filter(|f| f[0] == "R")
            .collect::<Vec<_>>()
            .try_into()
            .expect("one R line");
        assert_eq!(
            fold.len(),
            4,
            "R, the header's bits, the body, the bound: {fold:?}"
        );
        assert_eq!(
            fold[3],
            uniform.to_string(),
            "the bound's child is the uniform's dense id"
        );
    }

    /// Text dump of the subgraph reachable from `root`: nodes in ascending
    /// original id order (children precede parents), ids remapped dense,
    /// constants as bit patterns, buffer identities as dense ordinals. The
    /// loader in `pixelflow-search/src/runtime.rs` is the inverse. Duplicated
    /// verbatim in `pixelflow-graphics/tests/production_glyph_arena_dump.rs`
    /// rather than shared, because a unit test and an integration test share no
    /// code, and `pixelflow-ir` must not grow a test-only serializer.
    fn dump_arena(
        arena: &ExprArena,
        root: pixelflow_ir::ExprId,
        name: &str,
        path: &std::path::Path,
    ) {
        use core::fmt::Write as _;
        use pixelflow_ir::{ExprData, Node, SideTable};
        let dag = arena.dag();
        let mut reachable = dag.side_table(false);
        for n in arena.at(root).descendants() {
            reachable[n] = true;
        }
        let mut out = std::string::String::new();
        writeln!(out, "# pixelflow arena dump v1").expect("fmt");
        writeln!(out, "name {name}").expect("fmt");
        let mut idents: Vec<BufferIdentity> = Vec::new();
        for decl in arena.buffers() {
            let ord = match idents.iter().position(|i| *i == decl.id) {
                Some(p) => p,
                None => {
                    idents.push(decl.id);
                    idents.len() - 1
                }
            };
            writeln!(out, "buf {ord} {} {}", decl.width, decl.height).expect("fmt");
        }
        // Arguments, in slot order, with the default each slot holds — so a
        // loader can redeclare them and `Un <slot>` below names a real slot.
        // (Earlier dumps had `Un` lines and no declarations; nothing that
        // read them could rebuild the uniform table.)
        for decl in arena.uniforms() {
            writeln!(
                out,
                "uni {}",
                decl.default
                    .expect("a dumped argument has a value")
                    .to_bits()
            )
            .expect("fmt");
        }
        let mut dense = dag.side_table(u32::MAX);
        let mut next = 0u32;
        let d = |dense: &SideTable<u32>, n: Node<'_, ExprData>| -> u32 {
            let v = dense[n];
            assert_ne!(v, u32::MAX, "child dumped before parent");
            v
        };
        for n in dag.iter() {
            if !reachable[n] {
                continue;
            }
            let kids = n.kids();
            match (n.get(), &*kids) {
                (ExprData::Placeholder(identity), _) => {
                    panic!("snapshot: fold index scope {identity} escaped without its binder")
                }
                (ExprData::Var(i), _) => writeln!(out, "V {i}"),
                (ExprData::Const(pixelflow_ir::Lit::Int(v)), _) => writeln!(out, "I {v}"),
                (ExprData::Const(v), _) => writeln!(out, "C {}", v.bits()),
                (ExprData::Buffer(b), _) => writeln!(out, "B {}", b.0),
                (ExprData::Uniform(u), _) => writeln!(out, "Un {}", u.0),
                (ExprData::Op(k), &[a]) => writeln!(out, "U {k:?} {}", d(&dense, a)),
                (ExprData::Op(k), &[a, b]) => {
                    writeln!(out, "Bi {k:?} {} {}", d(&dense, a), d(&dense, b))
                }
                (ExprData::Op(k), &[a, b, c]) => writeln!(
                    out,
                    "T {k:?} {} {} {}",
                    d(&dense, a),
                    d(&dense, b),
                    d(&dense, c)
                ),
                // A value bound's child follows the body, as the header's
                // marker says (`FoldHeader::to_bits`).
                (ExprData::Reduce(header), &[body, ref values @ ..]) => {
                    let values: std::string::String = values
                        .iter()
                        .map(|&child| format!(" {}", d(&dense, child)))
                        .collect();
                    writeln!(out, "R {} {}{values}", header.to_bits(), d(&dense, body))
                }
                (other, _) => {
                    panic!(
                        "{name}: production arena contains {other:?}, which optimize_runtime bails on"
                    )
                }
            }
            .expect("fmt");
            dense[n] = next;
            next += 1;
        }
        writeln!(out, "root {}", d(&dense, arena.at(root))).expect("fmt");
        std::fs::write(path, out).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    }
}
