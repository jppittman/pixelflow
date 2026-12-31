//! # Scenes
//!
//! Packed scenes write finished pixel words directly to the destination, in
//! bands that share no word. [`Scene::render`] draws them all on the calling
//! thread. The [renderer](crate::render::renderer) gives them to several.
//! The pixel type `P` is carried on [`Scene<P>`], so format agreement between
//! a compiled scene and its target [`Frame<P, M>`] is enforced at compile time.

use crate::colors::Rgba;
use crate::render::Pixel;
use crate::render::cell_grid::{
    CellGridPackedFrame, CellGridPackedManifold, CellGridShape, CellGridSnapshot, CellGridSource,
    GridView, TileDemand,
};
use crate::render::color::PlatformPixel;
use crate::render::frame::Frame;
use crate::render::packed::{PackedFrame, PackedManifold};
use core::ops::{Deref, DerefMut, Range};
use pixelflow_core::{IndexRange, Lattice};

/// A division of a plane's words into whole-row bands that share no word.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bands {
    len: usize,
    band: usize,
}

impl Bands {
    #[must_use]
    pub(crate) fn of_rows([width, height]: [usize; 2], rows: usize) -> Self {
        Self {
            len: width.checked_mul(height).expect("band length overflow"),
            band: width
                .checked_mul(rows.min(height))
                .expect("band size overflow")
                .max(1),
        }
    }

    #[must_use]
    pub(crate) fn count(&self) -> usize {
        self.len.div_ceil(self.band)
    }

    #[must_use]
    pub(crate) fn words(&self, index: usize) -> Option<Range<usize>> {
        let start = index.checked_mul(self.band)?;
        (start < self.len).then(|| start..start.saturating_add(self.band).min(self.len))
    }
}

/// A packed frame or a grid awaiting specialization for pixel format P.
#[derive(Clone)]
pub struct Scene<P: Pixel = PlatformPixel>(Content<P>);

#[derive(Clone)]
enum Content<P: Pixel> {
    Packed(Prepared<P>),
    Grid(CellGridSource),
}

/// A pass only receives fully bound frames.
#[derive(Clone)]
pub(crate) struct Prepared<P: Pixel> {
    frame: PackedFrame<P>,
    tiles: Option<TileDemand>,
}

impl<P: Pixel> From<CellGridSource> for Scene<P> {
    fn from(source: CellGridSource) -> Self {
        Self(Content::Grid(source))
    }
}

impl<P: Pixel> From<PackedFrame<P>> for Scene<P> {
    fn from(frame: PackedFrame<P>) -> Self {
        Self(Content::Packed(Prepared { frame, tiles: None }))
    }
}

impl<P: Pixel> From<CellGridPackedFrame<P>> for Prepared<P> {
    fn from(cell: CellGridPackedFrame<P>) -> Self {
        let (frame, tiles) = cell.into_parts();
        Self { frame, tiles }
    }
}

impl<P: Pixel> From<CellGridPackedFrame<P>> for Scene<P> {
    fn from(cell: CellGridPackedFrame<P>) -> Self {
        Self(Content::Packed(cell.into()))
    }
}

/// Compile a color field for CPU rendering at the frame extent.
/// The pixel type `P` determines the byte order.
#[must_use]
pub fn compile_packed_for<P: Pixel>(color: &Rgba, frame: [u32; 2]) -> PackedManifold<P> {
    PackedManifold::<P>::compile(color, frame)
}

/// [`compile_packed_for`] with THIS platform's pixel byte order.
#[must_use]
pub fn compile_platform_packed(color: &Rgba, frame: [u32; 2]) -> PackedManifold {
    compile_packed_for::<PlatformPixel>(color, frame)
}

/// Compile a color field into resident power-of-two row spans up to `max_span`
/// so window resizes reschedule without recompiling.
#[must_use]
pub fn compile_packed_resizable_for<P: Pixel>(color: &Rgba, max_span: u32) -> PackedManifold<P> {
    PackedManifold::<P>::compile_resizable(color, max_span)
}

/// [`compile_packed_resizable_for`] with THIS platform's pixel byte order.
#[must_use]
pub fn compile_platform_packed_resizable(color: &Rgba, max_span: u32) -> PackedManifold {
    compile_packed_resizable_for::<PlatformPixel>(color, max_span)
}

/// A solid colour as a packed scene for the pixel format `P`: four constant
/// channel kernels over a `frame[0] × frame[1]` lattice, nothing bound.
///
/// # Panics
///
/// Panics for a `P` with no packed RGBA form, on a degenerate frame extent,
/// or if the kernel fails to compile.
#[must_use]
pub fn constant_scene_for<P: Pixel>(rgba: [f32; 4], frame: [u32; 2]) -> Scene<P> {
    let color = Rgba::from(rgba.map(pixelflow_core::Kernel::constant));
    Scene::from(compile_packed_for::<P>(&color, frame).frame())
}

/// [`constant_scene_for`] with THIS platform's pixel byte order.
///
/// # Panics
///
/// Panics on a degenerate frame extent, or if the kernel fails to compile.
#[must_use]
pub fn constant_platform_scene(rgba: [f32; 4], frame: [u32; 2]) -> Scene {
    constant_scene_for::<PlatformPixel>(rgba, frame)
}

/// Compose the cell grid's four channel kernels and compile them at its
/// frame's shape for the pixel format `P`, taking byte order from `P` itself.
///
/// Use [`compile_platform_cell_grid`] for animated metrics in the platform
/// format. For layouts that change on resize, use
/// [`CellGridView`](crate::render::cell_grid::CellGridView).
///
/// # Panics
///
/// Panics for a `P` with no packed RGBA form, on a degenerate shape, or if
/// compilation fails.
#[must_use]
pub fn compile_cell_grid_for<P: Pixel>(
    shape: CellGridShape,
    default_bg: [f32; 4],
) -> CellGridPackedManifold<P> {
    CellGridPackedManifold::<P>::compile(shape, default_bg)
}

/// Compile the packed cell-grid program with THIS platform's pixel byte
/// order, which [`PlatformPixel`] is the single statement of.
#[must_use]
pub fn compile_platform_cell_grid(
    shape: CellGridShape,
    default_bg: [f32; 4],
) -> CellGridPackedManifold {
    compile_cell_grid_for::<PlatformPixel>(shape, default_bg)
}

impl<P: Pixel> core::fmt::Debug for Scene<P> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Scene")
            .field("extent", &self.extent())
            .finish_non_exhaustive()
    }
}

impl<P: Pixel> Scene<P> {
    /// The frame extent `[width, height]` this scene was compiled for.
    #[must_use]
    pub fn extent(&self) -> [u32; 2] {
        match &self.0 {
            Content::Packed(p) => p.frame.manifold().extent(),
            Content::Grid(g) => [g.layout.shape.frame_w, g.layout.shape.frame_h],
        }
    }

    pub(crate) fn prepare(self, view: &mut GridView<P>) -> Prepared<P> {
        match self.0 {
            Content::Packed(p) => p,
            Content::Grid(g) if g.layout.shape.rows == 0 || g.layout.shape.cols == 0 => {
                let shape = g.layout.shape;
                let color = Rgba::from(g.layout.border.map(pixelflow_core::Kernel::constant));
                let frame =
                    compile_packed_for::<P>(&color, [shape.frame_w.max(1), shape.frame_h.max(1)])
                        .frame();
                Prepared { frame, tiles: None }
            }
            Content::Grid(g) => view
                .frame(
                    g.layout.shape,
                    g.layout.metrics,
                    CellGridSnapshot {
                        cells: g.cells,
                        atlas: g.atlas,
                        border: g.layout.border,
                    },
                )
                .into(),
        }
    }

    /// Render this scene into `frame` on the calling thread. Finished pixels land
    /// straight in the frame's memory, `frame.pitch()` apart row to row.
    pub fn render<M: DerefMut<Target = [P]>>(&self, frame: &mut Frame<P, M>) {
        match &self.0 {
            Content::Packed(p) => p.render(frame),
            Content::Grid(_) => self.clone().prepare(&mut GridView::default()).render(frame),
        }
    }
}

impl<P: Pixel> Prepared<P> {
    pub(crate) fn missing_tiles(&self, plane: [usize; 2], out: &mut Vec<(f32, f32)>) {
        if let Some(tiles) = &self.tiles {
            tiles.missing(plane[1], out);
        }
    }

    pub(crate) fn fill_tile(&self, origin: (f32, f32)) {
        self.tiles
            .as_ref()
            .expect("a tile requires a grid")
            .fill_tile(origin);
    }

    fn render<M: DerefMut<Target = [P]>>(&self, frame: &mut Frame<P, M>) {
        let plane = plane_of(frame);
        let bands = self.bands(plane);
        for band in 0..bands.count() {
            let words = bands.words(band).expect("a band below the count");
            let start = words.start;
            self.draw(plane, start, &mut frame.as_u32_slice_mut()[words]);
        }
    }

    /// The bands of a frame of `P` that this scene is drawn in.
    pub(crate) fn bands(&self, extent: [usize; 2]) -> Bands {
        let rows = if self.frame.row_x().is_some() {
            1
        } else if self.frame.band_y().is_some() {
            pixelflow_core::Manifold::DEFAULT_BAND_ROWS as usize
        } else {
            extent[1]
        };
        Bands::of_rows(extent, rows)
    }

    /// Draw one of [`bands`](Self::bands): the words from `start` on.
    pub(crate) fn draw(&self, extent: [usize; 2], start: usize, out: &mut [u32]) {
        let width = extent[0];
        let y0 = start / width;
        let rows = out.len() / width;
        if let Some(tiles) = &self.tiles {
            tiles.fill(y0, rows);
        }
        if let Some(row_x) = self.frame.row_x() {
            let band_y = self.frame.band_y();
            let max_pow2 = 1usize << self.frame.manifold().extent()[0].ilog2().saturating_sub(1);
            let mut pos = start;
            let mut rem = out;
            while !rem.is_empty() {
                let x = pos % width;
                let y = pos / width;
                let max_len = rem.len().min(width - x);
                let count = (1usize << max_len.ilog2()).min(max_pow2);
                let (region, rest) = rem.split_at_mut(count);
                let mut block = self.frame.manifold().block();
                block.set(row_x, x as f32).ok();
                if let Some(by) = band_y {
                    block.set(by, y as f32).ok();
                }
                let bound = self.frame.manifold().with_uniforms(&block);
                Lattice::from_buffer(IndexRange::new(0, 0, count, 1), region).collapse(&bound);
                pos += count;
                rem = rest;
            }
        } else {
            Lattice::from_buffer(IndexRange::new(0, 0, width, rows), out)
                .collapse(&self.frame.manifold_at(y0));
        }
    }
}

/// How `frame` lies in its memory: a dense `[pitch, height]` buffer.
pub(crate) fn plane_of<P: Pixel, M: Deref<Target = [P]>>(frame: &Frame<P, M>) -> [usize; 2] {
    [
        frame.pitch(),
        if frame.width == 0 { 0 } else { frame.height },
    ]
}

#[cfg(test)]
const STRIPE_ROWS: usize = 8;

#[cfg(test)]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::render::cell_grid::{CELL_STRIDE, CellGridMetrics, CellGridShape};
    use crate::render::color::Rgba8;
    use crate::render::renderer::tests::drawn_by;
    use pixelflow_core::Kernel;
    use std::sync::Arc;

    /// A 2×2 grid of solid/half tiles; oracle is the scalar blend math.
    fn scene() -> Scene<Rgba8> {
        let (aw, ah, slot) = (12usize, 6usize, 6usize);
        let mut atlas = vec![0.0f32; aw * ah];
        for r in 0..4 {
            for c in 0..4 {
                atlas[(1 + r) * aw + 1 + c] = 1.0; // tile 0: solid
                atlas[(1 + r) * aw + slot + 1 + c] = 0.5; // tile 1: half
            }
        }
        let shape = CellGridShape {
            cols: 2,
            rows: 2,
            atlas_width: aw as u32,
            atlas_height: ah as u32,
            frame_w: 10,
            frame_h: 10,
        };
        let metrics = CellGridMetrics {
            cell_w: 4.0,
            cell_h: 4.0,
            density: 1.0,
            tile_w: 4,
            tile_h: 4,
            scale: 1.0,
        };
        let program = compile_cell_grid_for::<Rgba8>(shape, [0.25, 0.25, 0.25, 1.0]);
        #[rustfmt::skip]
        let cells = vec![
            // (0,0): solid tile, red on black
            1.0, 1.0,  1.0, 0.0, 0.0, 1.0,  0.0, 0.0, 0.0, 1.0,
            // (1,0): half tile, white on blue
            7.0, 1.0,  1.0, 1.0, 1.0, 1.0,  0.0, 0.0, 1.0, 1.0,
            // (0,1): half tile, green on black
            7.0, 1.0,  0.0, 1.0, 0.0, 1.0,  0.0, 0.0, 0.0, 1.0,
            // (1,1): solid tile, black on white
            1.0, 1.0,  0.0, 0.0, 0.0, 1.0,  1.0, 1.0, 1.0, 1.0,
        ];
        Scene::from(program.frame(&program.params(&metrics), Arc::new(cells), Arc::new(atlas)))
    }

    #[test]
    fn cell_grid_scene_packs_blended_channels() {
        let scene = scene();
        // 10×10 frame: the 8×8 grid plus a margin of default background.
        let mut frame = Frame::<Rgba8>::new(10, 10);
        scene.render(&mut frame);

        let px = |x: usize, y: usize| frame.data[y * 10 + x];
        // Cell (0,0) interior: coverage 1 → pure red.
        assert_eq!((px(1, 1).r(), px(1, 1).g(), px(1, 1).b()), (255, 0, 0));
        // Cell (1,0) interior: coverage ½ of white over blue → (128, 128, 255)ish.
        let p = px(5, 1);
        assert!(p.r() >= 126 && p.r() <= 129, "half blend r = {}", p.r());
        assert_eq!(p.b(), 255);
        // Cell (1,1) interior: black over white at coverage 1 → black.
        assert_eq!(px(5, 5).r(), 0);
        // Outside the grid: the default background (0.25 → ~64).
        let m = px(9, 9);
        assert!(m.r() >= 62 && m.r() <= 66, "margin r = {}", m.r());
    }

    /// Which worker draws which stripe is a scheduling decision, and no
    /// scheduling decision may be visible in the pixels. The width here is
    /// deliberately not a whole number of SIMD batches, so each stripe's last
    /// column is also the partial-batch case, and the height spans more than
    /// one stripe so the cursor is actually contended.
    #[test]
    fn how_the_stripes_are_shared_out_does_not_change_pixels() {
        let (w, h) = (9u32, (STRIPE_ROWS * 3 + 1) as u32);
        // A coordinate ramp: every pixel's value names where it was sampled,
        // so a stripe placed at the wrong row is a different colour, not a
        // coincidentally equal one.
        let ramp = |scale: f32| {
            Kernel::x()
                .add(&Kernel::y().mul(&Kernel::constant(scale)))
                .mul(&Kernel::constant(1.0 / 255.0))
        };
        let channels = [ramp(1.0), ramp(3.0), ramp(7.0), Kernel::constant(1.0)];
        let color = Rgba::from(&channels);
        let scene = Scene::from(compile_packed_for::<Rgba8>(&color, [w, h]).frame());
        let mut one = Frame::<Rgba8>::new(w, h);
        scene.render(&mut one);
        for threads in [1usize, 2, 3, 8, 16] {
            let many = drawn_by(threads, &scene, Frame::<Rgba8>::new(w, h));
            assert_eq!(
                one.data, many.data,
                "{threads} helpers rendered different pixels than the caller"
            );
        }
    }

    #[test]
    fn platform_wrapper_needs_no_shifts_from_the_caller() {
        let (aw, ah) = (12usize, 6usize);
        let atlas = vec![0.0f32; aw * ah];
        let shape = CellGridShape {
            cols: 2,
            rows: 2,
            atlas_width: aw as u32,
            atlas_height: ah as u32,
            frame_w: 8,
            frame_h: 8,
        };
        let metrics = CellGridMetrics {
            cell_w: 4.0,
            cell_h: 4.0,
            density: 1.0,
            tile_w: 4,
            tile_h: 4,
            scale: 1.0,
        };
        let program = super::compile_platform_cell_grid(shape, [0.0, 0.0, 0.0, 1.0]);
        // Zero coverage everywhere, so every in-grid pixel shows its cell's
        // BACKGROUND — which must be opaque for the alpha assertion to hold.
        let mut cells = vec![0.0f32; shape.cells_len()];
        for cell in cells.chunks_mut(CELL_STRIDE) {
            cell[9] = 1.0; // bg_a
        }
        let frame_data = program.frame(&program.params(&metrics), Arc::new(cells), Arc::new(atlas));
        // The platform wrapper packs for PlatformPixel, so the frame must BE
        // PlatformPixel — pairing it with a hardcoded format is the mistake
        // the render-time format guard exists to catch, and did catch here
        // (this test asserted Rgba8 and failed on Linux, where the platform
        // is Bgra8). Alpha is byte 3 in both orders, so the assertion below
        // is the one claim that holds whichever platform runs it.
        let mut frame = Frame::<crate::render::color::PlatformPixel>::new(8, 8);
        Scene::from(frame_data).render(&mut frame);
        assert!(
            frame.data.iter().all(|p| p.0 >> 24 == 255),
            "alpha lane must be opaque regardless of platform byte order"
        );
    }

    /// The shader-author path: four channel kernels and a frame size, with
    /// nothing bound. No geometry, no buffers, no `Manifold`.
    #[test]
    fn four_channel_kernels_and_a_frame_size_are_a_scene() {
        let k = Kernel::constant;
        // r ramps across the frame, g down it, b and a constant.
        let channels = [
            Kernel::x().mul(&k(1.0 / 8.0)),
            Kernel::y().mul(&k(1.0 / 8.0)),
            k(0.0),
            k(1.0),
        ];
        let program = compile_packed_for::<Rgba8>(&Rgba::from(&channels), [8, 8]);
        let scene = Scene::from(program.frame());
        let mut frame = Frame::<Rgba8>::new(8, 8);
        scene.render(&mut frame);

        for y in 0..8usize {
            for x in 0..8usize {
                let p = frame.data[y * 8 + x];
                let expect = |v: f32| ((v * 255.0).clamp(0.0, 255.0)) as u8;
                assert_eq!(
                    (p.r(), p.g(), p.b(), p.a()),
                    (
                        expect((x as f32 + 0.5) / 8.0),
                        expect((y as f32 + 0.5) / 8.0),
                        0,
                        255
                    ),
                    "pixel ({x}, {y})"
                );
            }
        }
    }

    /// A shader authored in point space targets a denser device frame by
    /// PRECOMPOSITION — `Kernel::at` on the channel kernels, in the language
    /// — not by a wrapper somewhere downstream. The scale is spent at compile
    /// time, so nothing per-frame has to know about it.
    #[test]
    fn a_point_space_shader_reaches_a_denser_frame_by_precomposition() {
        let k = Kernel::constant;
        let red = Kernel::x().mul(&k(1.0 / 16.0));
        let channels = |r: Kernel| [r, k(0.0), k(0.0), k(1.0)];

        // Authored over a 16-point-wide surface...
        let points = compile_packed_for::<Rgba8>(&Rgba::from(channels(red.clone())), [16, 16]);
        let mut point_frame = Frame::<Rgba8>::new(16, 16);
        Scene::from(points.frame()).render(&mut point_frame);

        // ...and sampled on a 2x device grid: x_point = x_device / 2.
        let half = |v: &Kernel| v.mul(&k(0.5));
        let device = compile_packed_for::<Rgba8>(
            &Rgba::from(channels(red.at(half(&Kernel::x()), half(&Kernel::y())))),
            [32, 32],
        );
        let mut device_frame = Frame::<Rgba8>::new(32, 32);
        Scene::from(device.frame()).render(&mut device_frame);

        for (x, px) in device_frame.data[..32].iter().enumerate() {
            let expected = (((x as f32 + 0.5) * 0.5 / 16.0) * 255.0) as u8;
            assert_eq!(
                px.r(),
                expected,
                "device column {x} does not sample point space"
            );
        }
        // The two agree where they sample the same point: device pixel 2i+…
        // straddles point pixel i, so the point frame's value is between the
        // device frame's two.
        for i in 0..16usize {
            let (lo, hi) = (
                device_frame.data[2 * i].r(),
                device_frame.data[2 * i + 1].r(),
            );
            let mid = point_frame.data[i].r();
            assert!(
                lo <= mid && mid <= hi,
                "point column {i} ({mid}) is not between device columns ({lo}, {hi})"
            );
        }
    }

    #[test]
    fn stripe_split_matches_single_threaded() {
        let scene = scene();
        let mut one = Frame::<Rgba8>::new(9, 8);
        scene.render(&mut one);
        let many = drawn_by(4, &scene, Frame::new(9, 8));
        assert_eq!(one.data, many.data, "thread count must not change pixels");
    }

    /// Render `scene` into a `w × h` frame whose rows are `pitch` apart, the
    /// padding pre-filled with a sentinel no kernel here produces.
    fn render_pitched(
        scene: &Scene<Rgba8>,
        (w, h): (u32, u32),
        pitch: u32,
        threads: usize,
    ) -> Frame<Rgba8> {
        let memory = vec![Rgba8(PADDING); (pitch * h) as usize];
        drawn_by(threads, scene, Frame::from_memory(memory, w, h, pitch))
    }

    /// Never a packed pixel of the scenes below: their alpha is opaque.
    const PADDING: u32 = 0x00C0_FFEE;

    /// The law a pitch exists for: `index(collapse(f) into frame) = f`
    /// whatever the rows' spacing. Checked over both scene shapes with a height
    /// spanning several stripes and a pitch that is not a whole number of SIMD
    /// batches.
    #[test]
    fn a_pitched_frame_indexes_like_a_dense_one() {
        let (w, h) = (9u32, (STRIPE_ROWS * 2 + 3) as u32);
        let ramp = |scale: f32| {
            Kernel::x()
                .add(&Kernel::y().mul(&Kernel::constant(scale)))
                .mul(&Kernel::constant(1.0 / 255.0))
        };
        let color = Rgba::from(&[ramp(1.0), ramp(3.0), ramp(7.0), Kernel::constant(1.0)]);
        let ramp_scene = Scene::from(compile_packed_for::<Rgba8>(&color, [w, h]).frame());

        for (name, scene, extent) in [
            ("packed ramp", ramp_scene, (w, h)),
            ("cell grid", scene(), (10, 10)),
        ] {
            let mut dense = Frame::<Rgba8>::new(extent.0, extent.1);
            scene.render(&mut dense);
            for (pitch, threads) in [(extent.0 + 1, 1), (extent.0 + 7, 3), (extent.0 * 2, 8)] {
                let pitched = render_pitched(&scene, extent, pitch, threads);
                assert_eq!(pitched.pitch(), pitch as usize);
                for y in 0..extent.1 as usize {
                    let row =
                        &pitched.data[y * pitch as usize..y * pitch as usize + extent.0 as usize];
                    assert_eq!(
                        row,
                        &dense.data[y * extent.0 as usize..(y + 1) * extent.0 as usize],
                        "{name}: row {y} at pitch {pitch} differs from the dense frame"
                    );
                }
                assert_eq!(
                    pitched.convert::<Rgba8>().data,
                    dense.data,
                    "{name}: converting drops exactly the padding"
                );
            }
        }
    }
}

#[cfg(test)]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod pixel_format_tests {
    use super::*;
    use crate::render::cell_grid::{CELL_STRIDE, CellGridMetrics, CellGridShape};
    use crate::render::color::{Bgra8, Rgba8};
    use std::sync::Arc;

    /// Both packed formats work when the kernel is compiled for them.
    #[test]
    fn each_packed_format_renders_through_its_own_shifts() {
        let (aw, ah) = (12usize, 6usize);
        let shape = CellGridShape {
            cols: 2,
            rows: 2,
            atlas_width: aw as u32,
            atlas_height: ah as u32,
            frame_w: 8,
            frame_h: 8,
        };
        let metrics = CellGridMetrics {
            cell_w: 4.0,
            cell_h: 4.0,
            density: 1.0,
            tile_w: 4,
            tile_h: 4,
            scale: 1.0,
        };
        // Opaque red background everywhere: coverage is zero (empty atlas),
        // so every in-grid pixel is its cell's background.
        let mut cells = vec![0.0f32; shape.cells_len()];
        for cell in cells.chunks_mut(CELL_STRIDE) {
            cell[6] = 1.0; // bg_r
            cell[9] = 1.0; // bg_a
        }
        let atlas = Arc::new(vec![0.0f32; aw * ah]);
        let cells = Arc::new(cells);

        let rgba_program = compile_cell_grid_for::<Rgba8>(shape, [1.0, 0.0, 0.0, 1.0]);
        let rgba = rgba_program.frame(&rgba_program.params(&metrics), cells.clone(), atlas.clone());
        let mut rf = Frame::<Rgba8>::new(8, 8);
        Scene::from(rgba).render(&mut rf);

        let bgra_program = compile_cell_grid_for::<Bgra8>(shape, [1.0, 0.0, 0.0, 1.0]);
        let bgra = bgra_program.frame(&bgra_program.params(&metrics), cells, atlas);
        let mut bf = Frame::<Bgra8>::new(8, 8);
        Scene::from(bgra).render(&mut bf);

        // Same color through both formats: the raw words differ (byte order),
        // the decoded channels agree.
        assert_ne!(rf.data[0].0, bf.data[0].0, "byte orders must differ");
        assert_eq!((rf.data[0].r(), rf.data[0].b()), (255, 0));
        assert_eq!((bf.data[0].r(), bf.data[0].b()), (255, 0));
    }
}
